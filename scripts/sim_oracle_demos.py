"""Run the scripted oracle on the MuJoCo pick-place task for several seeds.

    .venv\\Scripts\\python scripts\\sim_oracle_demos.py --tool suction --seeds 10 [--record DIR]

Prints one line per seed and `success k/N`; exit code 0 only if at least 90 % succeed.
Needs: pip install -r requirements-sim.txt
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Oracle demonstrations on the MuJoCo Lite 6")
    parser.add_argument("--tool", choices=("suction", "gripper"), default="suction")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--record", default=None, help="write one episode .npz per seed here")
    args = parser.parse_args(argv)

    import simulation

    if not simulation.is_available():
        parser.error(simulation.INSTALL_HINT)
    from simulation.env import Lite6PickEnv
    from simulation.oracle import OraclePolicy, run_episode

    env = Lite6PickEnv(tool=args.tool, image_size=(96, 96) if args.record else None)
    policy = OraclePolicy(env)
    wins = 0
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        recorder = None
        if args.record:
            from simulation.recorder import EpisodeRecorder, step_recorder

            recorder = EpisodeRecorder(Path(args.record), {"seed": seed, "tool": args.tool, "source": "oracle",
                                                           "orientation_varies": False})
        hook = step_recorder(env, recorder) if recorder is not None else None
        result = run_episode(env, policy, seed, on_step=hook)
        path = recorder.close(result["success"]) if recorder is not None else None
        wins += result["success"]
        print(f"seed {seed}: {'success' if result['success'] else 'FAIL'} "
              f"fault {result['fault']} {result['sim_time_s']:.1f} s" + (f" -> {path}" if path else ""))
    print(f"success {wins}/{args.seeds}")
    env.close()
    return 0 if wins >= 0.9 * args.seeds else 1


if __name__ == "__main__":
    sys.exit(main())
