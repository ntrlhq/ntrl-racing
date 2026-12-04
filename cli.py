"""NTRL Racing CLI: run | test | estop."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ntrl-racing", description="NTRL Racing UGV autonomy harness")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the control loop")
    run_p.add_argument("--config", default="configs/rc_rover.yaml")
    run_p.add_argument("--sim", action="store_true", help="Use sim embodiment")
    run_p.add_argument("--duration", type=float, default=None, help="Seconds to run")

    test_p = sub.add_parser("test", help="Start the bridge for the ego sim (or run headless scenario)")
    test_p.add_argument(
        "--scenario",
        default="sim/scenarios/stop_before_obstacle.yaml",
        help="Headless YAML scenario (with --headless)",
    )
    test_p.add_argument(
        "--headless",
        action="store_true",
        help="Run YAML scenario without UI (CI)",
    )
    test_p.add_argument(
        "--scene",
        default="procedural",
        help="always a random generated wilds (name is ignored)",
    )
    test_p.add_argument(
        "--no-browser",
        action="store_true",
        help="Start bridge without opening a browser",
    )
    test_p.add_argument("--host", default="127.0.0.1")
    test_p.add_argument("--port", type=int, default=8765)
    test_p.add_argument("--token", default=None, help="Bridge token (defaults to CANOPY_WS_TOKEN or a random token)")

    estop_p = sub.add_parser("estop", help="Software estop flag file")
    estop_g = estop_p.add_mutually_exclusive_group(required=True)
    estop_g.add_argument("--on", action="store_true")
    estop_g.add_argument("--off", action="store_true")
    # Repo-root flag — the same file `canopy run` and the bridge session poll
    estop_p.add_argument("--path", default=str(Path(__file__).resolve().parent / ".canopy_estop"))

    args = parser.parse_args(argv)

    if args.command == "estop":
        path = Path(args.path)
        if args.on:
            path.write_text("1\n", encoding="utf-8")
            print(f"software estop ON ({path})")
            return
        if path.exists():
            path.unlink()
        print(f"software estop OFF ({path})")
        return

    if args.command == "run":
        if args.duration is not None and args.duration <= 0.0:
            parser.error("--duration must be > 0")
        if not args.sim:
            print("Hardware is Phase δ and is not wired yet; pass --sim", file=sys.stderr)
            sys.exit(2)
        from canopy.runtime.loop import run_from_config_path

        result = asyncio.run(
            run_from_config_path(
                args.config,
                sim=True,
                duration_sec=args.duration,
                print_status=True,
            )
        )
        print(
            f"done ticks={result.ticks} duration={result.duration_sec:.1f}s "
            f"log={result.log_path} collided={result.collided}"
        )
        return

    if args.command == "test":
        if args.headless:
            from canopy.runtime.loop import run_scenario

            result, failures = asyncio.run(run_scenario(args.scenario))
            print(
                f"scenario done ticks={result.ticks} pose=({result.final_pose.x:.2f},"
                f"{result.final_pose.y:.2f}) min_dist={result.min_obstacle_distance:.2f} "
                f"collided={result.collided} stopped={result.stopped}"
            )
            if failures:
                for f in failures:
                    print(f"FAIL: {f}", file=sys.stderr)
                sys.exit(1)
            print("PASS")
            return

        from canopy.bridge.server import run_bridge

        asyncio.run(
            run_bridge(
                host=args.host,
                port=args.port,
                scene=args.scene,
                open_browser=not args.no_browser,
                token=args.token,
            )
        )
        return


if __name__ == "__main__":
    main()
