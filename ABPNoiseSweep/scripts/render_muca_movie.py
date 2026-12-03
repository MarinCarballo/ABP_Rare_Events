#!/usr/bin/env python3
"""Render saved adaptive MUCA trajectory states as a headless H.264 movie.

    python3 scripts/render_muca_movie.py --ffmpeg ffmpeg --check
    python3 scripts/render_muca_movie.py --fps 20 input.jld2 output.mp4

Each frame shows one complete physical trajectory and its endpoint along the
selected Markov chain. This does not turn adaptive MUCA frames into unbiased
physical samples or interpolate extra trajectory states.
"""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

try:
    import h5py
    import numpy as np
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
except ImportError as error:
    raise SystemExit("Movie rendering requires numpy, h5py, and matplotlib: " + str(error))


GROUP = "muca_movie_trajectories"


@dataclass(frozen=True)
class Frame:
    key: str
    chain_id: int
    mcmc_step: int
    iteration: int
    endpoint_x: float


def scalar(h5, key):
    if key not in h5:
        raise ValueError("Missing movie dataset: " + key)
    value = np.asarray(h5[key])
    if value.size != 1:
        raise ValueError("Expected one scalar at " + key)
    number = float(value.reshape(-1)[0])
    if not np.isfinite(number):
        raise ValueError("Nonfinite movie scalar at " + key)
    return number


def integer(h5, key):
    value = scalar(h5, key)
    if value != int(value):
        raise ValueError("Expected an integer at " + key)
    return int(value)


def read_xy(h5, key):
    x = np.asarray(h5[key + "/x"], dtype=float).reshape(-1)
    y = np.asarray(h5[key + "/y"], dtype=float).reshape(-1)
    if not len(x) or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid aligned x/y vectors at " + key)
    return x, y


def inspect_source(h5):
    """Collect the small endpoint trace and bounds, keeping one path in memory."""
    metadata = {name: scalar(h5, "metadata/" + name) for name in
                ("D", "v", "trajectory_T", "dt", "potential_lambda", "potential_k", "potential_active")}
    if any(metadata[name] <= 0 for name in ("D", "trajectory_T", "dt")):
        raise ValueError("Movie metadata D, trajectory_T and dt must be positive")
    if metadata["potential_active"] not in (0, 1):
        raise ValueError("Movie potential_active must be a Boolean")
    count = integer(h5, GROUP + "/n_saved")
    if count < 1:
        raise ValueError("No saved MUCA trajectories; enable MUCA capture and run adaptive learning")
    frames = []
    x_min, y_min, x_max, y_max = np.inf, np.inf, -np.inf, -np.inf
    for index in range(1, count + 1):
        key = f"{GROUP}/{index}"
        frame = Frame(key, integer(h5, key + "/chain_id"), integer(h5, key + "/mcmc_step"),
                      integer(h5, key + "/iteration"), scalar(h5, key + "/endpoint_x"))
        x, y = read_xy(h5, key)
        if not np.isclose(x[-1], frame.endpoint_x, rtol=1e-10, atol=1e-10):
            raise ValueError("Saved trajectory does not retain its recorded endpoint at " + key)
        x_min, x_max = min(x_min, float(x.min())), max(x_max, float(x.max()))
        y_min, y_max = min(y_min, float(y.min())), max(y_max, float(y.max()))
        frames.append(frame)
    if len({frame.chain_id for frame in frames}) != 1:
        raise ValueError("One evolution movie requires snapshots from a single recorded chain")
    frames.sort(key=lambda frame: (frame.mcmc_step, frame.iteration))
    if metadata["potential_active"]:
        # Include both known wells in the same existing potential, while keeping
        # every saved trajectory point inside the display extent.
        x_min, x_max = min(x_min, -1.2), max(x_max, 1.2)
        y_min, y_max = min(y_min, -.25), max(y_max, .25)
    return metadata, frames, padded_limits(x_min, x_max), padded_limits(y_min, y_max)


def padded_limits(low, high):
    padding = .05 * max(high - low, 1.)
    return low - padding, high + padding


def check_encoder(command, threads):
    executable = shutil.which(command)
    if executable is None:
        candidate = Path(command).expanduser()
        executable = str(candidate.resolve()) if candidate.is_file() else None
    if executable is None:
        raise ValueError("ffmpeg not found: " + command)
    # Actually encode one tiny frame, rather than only checking that an ffmpeg
    # file exists. The null muxer leaves no preflight output files.
    probe = subprocess.run(
        [executable, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
         "color=c=black:s=16x16:r=1", "-frames:v", "1", "-an", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-threads", str(threads), "-f", "null", "-"],
        capture_output=True, text=True, timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    if probe.returncode:
        raise RuntimeError("ffmpeg H.264/yuv420p check failed: " + probe.stderr.strip())
    return executable


def draw_potential(ax, metadata, x_limits, y_limits):
    if not metadata["potential_active"]:
        return
    x, y = np.meshgrid(np.linspace(*x_limits, 180), np.linspace(*y_limits, 180))
    f0 = .5 * metadata["potential_lambda"] * y**2
    fbar = 1 + .5 * metadata["potential_k"] * y**2
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        mixture = f0*fbar/(f0+fbar)
        potential = (x-1)**2 * (x+1)**2 * (fbar-mixture) + mixture
    potential = np.ma.masked_invalid(potential)
    if potential.count():
        levels = [value for value in (.05, .15, .3, .6, 1., 2.)
                  if potential.min() < value < potential.max()]
        if levels:
            ax.contour(x, y, potential, levels=levels, colors=".75", linewidths=.7)


def render(source, destination, *, fps, ffmpeg, threads):
    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    if not source.is_file():
        raise ValueError("Movie source does not exist: " + str(source))
    if source == destination:
        raise ValueError("Movie output must differ from the input snapshot file")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("The movie destination must end in .mp4")
    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    fig = None
    try:
        with h5py.File(source, "r") as h5:
            metadata, frames, x_limits, y_limits = inspect_source(h5)
            steps = np.array([frame.mcmc_step for frame in frames])
            endpoints = np.array([frame.endpoint_x for frame in frames])
            # 720 x 640, both even for H.264 yuv420p output.
            fig, (path_ax, trace_ax) = plt.subplots(
                2, 1, figsize=(9.4, 6.4), dpi=100,
                gridspec_kw={"height_ratios": [3., 1.2]},
            )
            fig.subplots_adjust(left=.08, right=.74, top=.88, bottom=.09, hspace=.39)
            draw_potential(path_ax, metadata, x_limits, y_limits)
            path_ax.set(xlim=x_limits, ylim=y_limits, xlabel="x(t)", ylabel="y(t)")
            path_ax.set_aspect("equal")
            path_ax.axvline(0, color=".6", ls="--", lw=.7)
            path_ax.grid(alpha=.18)
            path_line, = path_ax.plot([], [], color="#0072B2", lw=1.2)
            start, = path_ax.plot([], [], "o", color="#009E73", ms=4, label="Start")
            end, = path_ax.plot([], [], "s", color="#D55E00", ms=4, label="Endpoint")
            fig.legend(
                handles=[start, end], loc="upper left",
                bbox_to_anchor=(.77, .64), borderaxespad=0,
                frameon=False, fontsize=8,
            )
            text = fig.text(
                .77, .85, "", ha="left", va="top",
                fontsize=9, linespacing=1.5,
            )
            trace_ax.plot(steps, endpoints, color=".5", lw=.8)
            trace_ax.set(xlim=padded_limits(float(steps.min()), float(steps.max())),
                         ylim=padded_limits(float(endpoints.min()), float(endpoints.max())),
                         xlabel="Attempted MUCA moves in recorded chain", ylabel="Endpoint x(T)")
            trace_ax.grid(alpha=.18)
            cursor = trace_ax.axvline(steps[0], color="#0072B2", lw=1)
            current, = trace_ax.plot([], [], "o", color="#D55E00", ms=4)
            fig.suptitle(f"MUCA trajectory evolution: D={metadata['D']:g}, v={metadata['v']:g}, "
                         f"T={metadata['trajectory_T']:g}, lambda={metadata['potential_lambda']:g}", fontsize=10)
            descriptor, name = tempfile.mkstemp(prefix="."+destination.stem+".", suffix=".mp4", dir=destination.parent)
            os.close(descriptor)
            temporary = Path(name)
            writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=2200,
                extra_args=["-pix_fmt", "yuv420p", "-threads", str(threads), "-movflags", "+faststart"])
            print(f"Rendering {len(frames)} MUCA states from chain {frames[0].chain_id}; "
                  f"playback duration {len(frames)/fps:.1f} seconds", flush=True)
            progress_stride = max(1, len(frames)//20)
            with writer.saving(fig, str(temporary), dpi=100):
                for index, frame in enumerate(frames):
                    x, y = read_xy(h5, frame.key)
                    path_line.set_data(x, y)
                    start.set_data([x[0]], [y[0]])
                    end.set_data([x[-1]], [y[-1]])
                    cursor.set_xdata([frame.mcmc_step, frame.mcmc_step])
                    current.set_data([frame.mcmc_step], [frame.endpoint_x])
                    text.set_text(
                        f"MUCA iteration {frame.iteration}\n"
                        f"Chain {frame.chain_id}\n"
                        f"Frame {index + 1:,} / {len(frames):,}\n"
                        f"Attempted move {frame.mcmc_step:,}\n"
                        f"x(T) = {frame.endpoint_x:.3f}"
                    )
                    writer.grab_frame()
                    if (index+1) % progress_stride == 0 or index+1 == len(frames):
                        print(f"Encoded {index+1}/{len(frames)} frames", flush=True)
            if not temporary.stat().st_size:
                raise RuntimeError("ffmpeg produced an empty movie")
            os.replace(temporary, destination)
            temporary = None
    finally:
        if fig is not None:
            plt.close(fig)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print("Saved movie: " + str(destination), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", help="JLD2 with muca_movie_trajectories")
    parser.add_argument("destination", nargs="?", help="Destination MP4")
    parser.add_argument("--fps", type=float, default=20.)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg command or executable path")
    parser.add_argument("--ffmpeg-threads", type=int, default=2)
    parser.add_argument("--check", action="store_true", help="Check imports and a real H.264/yuv420p encode")
    args = parser.parse_args(argv)
    if not np.isfinite(args.fps) or args.fps <= 0 or args.ffmpeg_threads < 1:
        parser.error("FPS and ffmpeg thread count must be positive")
    if args.check and (args.source is not None or args.destination is not None):
        parser.error("--check does not take source/destination files")
    if not args.check and (args.source is None or args.destination is None):
        parser.error("Provide source and destination, or use --check")
    try:
        ffmpeg = check_encoder(args.ffmpeg, args.ffmpeg_threads)
        if args.check:
            print(f"Ready: numpy {np.__version__}, h5py {h5py.__version__}, matplotlib {matplotlib.__version__}; "
                  f"ffmpeg H.264/yuv420p works: {ffmpeg}")
        else:
            render(args.source, args.destination, fps=args.fps, ffmpeg=ffmpeg, threads=args.ffmpeg_threads)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print("Movie rendering failed: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
