"""Command-line entry point: `snake train | watch | eval | play | plot`."""

from __future__ import annotations

import argparse
import csv
import json
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from .game import SnakeGame

DEFAULT_RUNS_DIR = Path("runs")
SPEEDS = [5, 10, 15, 30, 60, 120, 240, 0]  # 0 = uncapped


# --------------------------------------------------------------------- helpers
def _speed_label(fps: int) -> str:
    return "max" if fps == 0 else f"{fps} fps"


def _step_speed(current: int, faster: bool) -> int:
    i = SPEEDS.index(current) if current in SPEEDS else 2
    i = min(i + 1, len(SPEEDS) - 1) if faster else max(i - 1, 0)
    return SPEEDS[i]


def _resolve_checkpoint(args) -> Path:
    if args.checkpoint:
        return Path(args.checkpoint)
    run_dir = args.runs_dir / args.run
    for name in ("best.pt", "checkpoint.pt"):
        if (run_dir / name).exists():
            return run_dir / name
    sys.exit(f"No checkpoint found in {run_dir}. Train first: snake train --run {args.run}")


def _load_policy(path: Path):
    import torch

    from .agent import AgentConfig, QNet

    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = AgentConfig(**d["config"])
    net = QNet(cfg.state_size, cfg.hidden, cfg.n_actions)
    net.load_state_dict(d["online"])
    net.eval()
    board = d.get("board", {"width": 20, "height": 20})
    return net, board, d


def _greedy(net, state: np.ndarray) -> int:
    import torch

    with torch.no_grad():
        return int(net(torch.from_numpy(state).unsqueeze(0)).argmax(1).item())


# ----------------------------------------------------------------------- train
METRIC_FIELDS = ["episode", "env_steps", "score", "length", "reason", "epsilon", "avg100", "loss", "elapsed_s"]


def cmd_train(args) -> None:
    import torch

    from .agent import AgentConfig, DQNAgent
    from .features import STATE_SIZE, encode_state

    torch.set_num_threads(args.threads)
    run_dir: Path = args.runs_dir / args.run
    ckpt_path = run_dir / "checkpoint.pt"
    metrics_path = run_dir / "metrics.csv"

    if ckpt_path.exists():
        print(f"Resuming run '{args.run}' from {ckpt_path}")
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        board = d["board"]
        if (args.width, args.height) != (board["width"], board["height"]) and args.board_given:
            print(f"  note: run was trained on {board['width']}x{board['height']}; keeping that size")
        agent = DQNAgent(AgentConfig(**d["config"]))
        agent.load_state_dict(d)
        stats = d["stats"]
        if stats.get("state_size", STATE_SIZE) != STATE_SIZE:
            sys.exit("Checkpoint was made with a different feature set; start a new --run.")
    else:
        print(f"Starting new run '{args.run}' in {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
        board = {"width": args.width, "height": args.height}
        cfg = AgentConfig(state_size=STATE_SIZE, lr=args.lr, gamma=args.gamma, eps_decay_steps=args.eps_decay)
        agent = DQNAgent(cfg, seed=args.seed)
        stats = {"episodes": 0, "record": 0, "best_avg": -1.0, "elapsed_s": 0.0, "state_size": STATE_SIZE}
        (run_dir / "config.json").write_text(json.dumps({"board": board, "agent": cfg.__dict__}, indent=2))

    game = SnakeGame(board["width"], board["height"], seed=args.seed)
    recent: deque[int] = deque(maxlen=100)
    if metrics_path.exists():
        with metrics_path.open() as f:
            for row in csv.DictReader(f):
                recent.append(int(row["score"]))
    new_file = not metrics_path.exists()
    metrics_f = metrics_path.open("a", newline="")
    writer = csv.DictWriter(metrics_f, fieldnames=METRIC_FIELDS)
    if new_file:
        writer.writeheader()

    def save(tag: str = "") -> None:
        data = agent.state_dict(include_buffer=not args.no_buffer)
        data["board"], data["stats"] = board, stats
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(data, tmp)
        tmp.replace(ckpt_path)  # atomic, so Ctrl-C mid-save can't corrupt it
        metrics_f.flush()
        if tag:
            print(f"  [saved checkpoint{tag}]")

    def save_best(avg: float) -> None:
        data = agent.state_dict(include_buffer=False)
        data["board"], data["stats"] = board, {**stats, "avg100": avg}
        torch.save(data, run_dir / "best.pt")

    renderer = None
    render_on = args.render
    fps = args.fps
    if args.render:
        from .render import Renderer

        renderer = Renderer(board["width"], board["height"], title=f"Snake DQN - {args.run}")

    stop = False

    def on_sigint(*_):
        nonlocal stop
        if stop:  # second Ctrl-C: bail immediately
            raise KeyboardInterrupt
        stop = True
        print("\nStopping after this step (Ctrl-C again to force)...")

    signal.signal(signal.SIGINT, on_sigint)

    start_ep = stats["episodes"]
    t0 = time.time() - stats["elapsed_s"]
    losses: list[float] = []
    paused = False
    print(
        f"board {board['width']}x{board['height']} | episodes so far {start_ep} | "
        f"env steps {agent.env_steps} | epsilon {agent.epsilon:.3f}"
    )
    if renderer:
        print("Window keys: V toggle rendering (fast training)  +/- speed  space pause  Q quit")

    try:
        while not stop:
            if args.episodes and stats["episodes"] - start_ep >= args.episodes:
                break
            game.reset()
            state = encode_state(game)
            while not game.done and not stop:
                if renderer:
                    # Even when not drawing, pump events now and then so the window stays responsive.
                    if render_on or agent.env_steps % 200 == 0:
                        for ev in renderer.poll():
                            if ev == "quit":
                                stop = True
                            elif ev == "toggle":
                                render_on = not render_on
                                if not render_on:
                                    renderer.draw_paused("Training at full speed - press V to watch")
                            elif ev == "faster":
                                fps = _step_speed(fps, True)
                            elif ev == "slower":
                                fps = _step_speed(fps, False)
                            elif ev == "pause":
                                paused = not paused
                    if paused:
                        renderer.tick(15)
                        continue

                action = agent.act(state)
                result = game.step(action)
                next_state = encode_state(game)
                loss = agent.observe(state, action, result.reward, next_state, result.done)
                if loss is not None:
                    losses.append(loss)
                state = next_state

                if renderer and render_on:
                    avg = np.mean(recent) if recent else 0.0
                    renderer.draw(
                        game,
                        hud=f"Game {stats['episodes'] + 1}   Score {game.score}   Record {stats['record']}",
                        sub=f"avg100 {avg:.1f}   eps {agent.epsilon:.3f}   {_speed_label(fps)}   [V] fast-train",
                    )
                    if fps:
                        renderer.tick(fps)

            if not game.done:  # interrupted mid-game; don't log a partial episode
                break

            stats["episodes"] += 1
            stats["record"] = max(stats["record"], game.score)
            stats["elapsed_s"] = time.time() - t0
            recent.append(game.score)
            avg = float(np.mean(recent))
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            losses.clear()

            writer.writerow(
                {
                    "episode": stats["episodes"],
                    "env_steps": agent.env_steps,
                    "score": game.score,
                    "length": len(game.body),
                    "reason": result.reason,
                    "epsilon": round(agent.epsilon, 4),
                    "avg100": round(avg, 3),
                    "loss": round(mean_loss, 5),
                    "elapsed_s": round(stats["elapsed_s"], 1),
                }
            )

            if len(recent) >= min(100, args.save_every) and avg > stats["best_avg"]:
                stats["best_avg"] = avg
                save_best(avg)

            if stats["episodes"] % args.log_every == 0:
                print(
                    f"ep {stats['episodes']:6d} | score {game.score:3d} | avg100 {avg:6.2f} | "
                    f"record {stats['record']:3d} | eps {agent.epsilon:.3f} | "
                    f"steps {agent.env_steps:8d} | {result.reason:7s} | {stats['elapsed_s'] / 60:5.1f} min"
                )
            if stats["episodes"] % args.save_every == 0:
                save()
                _write_plot(metrics_path, run_dir / "progress.png")
    finally:
        stats["elapsed_s"] = time.time() - t0
        save(" before exit")
        metrics_f.close()
        _write_plot(metrics_path, run_dir / "progress.png")
        if renderer:
            renderer.close()
        print(
            f"Run '{args.run}': {stats['episodes']} episodes, record {stats['record']}, "
            f"best avg100 {stats['best_avg']:.2f}. Resume with: snake train --run {args.run}"
        )


# ----------------------------------------------------------------- watch/eval
def cmd_watch(args) -> None:
    from .features import encode_state
    from .render import Renderer

    path = _resolve_checkpoint(args)
    net, board, d = _load_policy(path)
    print(f"Loaded {path} (trained {d['stats']['episodes']} episodes)")
    game = SnakeGame(board["width"], board["height"], seed=args.seed)
    r = Renderer(board["width"], board["height"], title=f"Snake DQN - watching {path}")
    fps = args.fps
    scores: list[int] = []
    paused = False
    try:
        while True:
            game.reset()
            while not game.done:
                for ev in r.poll():
                    if ev == "quit":
                        return
                    if ev == "faster":
                        fps = _step_speed(fps, True)
                    elif ev == "slower":
                        fps = _step_speed(fps, False)
                    elif ev == "pause":
                        paused = not paused
                if paused:
                    r.tick(15)
                    continue
                game.step(_greedy(net, encode_state(game)))
                avg = np.mean(scores) if scores else 0
                r.draw(
                    game,
                    hud=f"Game {len(scores) + 1}   Score {game.score}",
                    sub=f"avg {avg:.1f} over {len(scores)}   {_speed_label(fps)}   +/- speed  space pause",
                )
                if fps:
                    r.tick(fps)
            scores.append(game.score)
            print(f"game {len(scores)}: score {game.score}")
            r.tick(2)
    finally:
        if scores:
            print(f"{len(scores)} games, mean {np.mean(scores):.2f}, max {max(scores)}")
        r.close()


def cmd_eval(args) -> None:
    from .features import encode_state

    path = _resolve_checkpoint(args)
    net, board, _ = _load_policy(path)
    game = SnakeGame(board["width"], board["height"], seed=args.seed)
    scores, reasons = [], {}
    for _ in range(args.games):
        game.reset()
        while not game.done:
            res = game.step(_greedy(net, encode_state(game)))
        scores.append(game.score)
        reasons[res.reason] = reasons.get(res.reason, 0) + 1
    s = np.array(scores)
    print(f"{path}: {args.games} greedy games on {board['width']}x{board['height']}")
    print(f"  mean {s.mean():.2f}  median {np.median(s):.0f}  max {s.max()}  min {s.min()}")
    print("  deaths: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())))


# ------------------------------------------------------------------------ play
def cmd_play(args) -> None:
    from .render import Renderer

    game = SnakeGame(args.width, args.height, seed=args.seed)
    r = Renderer(args.width, args.height, title="Snake")
    best = 0
    pending: list = []
    started = False
    try:
        while True:
            for ev in r.poll():
                if ev == "quit":
                    return
                if ev == "restart" or (ev == "pause" and game.done):
                    game.reset()
                    pending.clear()
                    started = False
                elif not isinstance(ev, str):
                    pending.append(ev)
                    started = True
            if not started:
                r.draw(game, hud=f"Score 0   Best {best}", banner="Arrow keys / WASD to start")
            elif game.done:
                best = max(best, game.score)
                r.draw(game, hud=f"Score {game.score}   Best {best}", banner="Game over - R to restart")
            else:
                # Buffer key presses so quick double-turns aren't lost between ticks.
                d = game.direction
                while pending:
                    nd = pending.pop(0)
                    if nd not in (d, d.opposite()):
                        d = nd
                        break
                game.step_direction(d)
                r.draw(game, hud=f"Score {game.score}   Best {best}")
            r.tick(args.fps)
    finally:
        r.close()


# ------------------------------------------------------------------------ plot
def _write_plot(metrics_path: Path, out: Path) -> None:
    if not metrics_path.exists():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eps, scores = [], []
    with metrics_path.open() as f:
        for row in csv.DictReader(f):
            eps.append(int(row["episode"]))
            scores.append(int(row["score"]))
    if not scores:
        return
    s = np.array(scores, dtype=float)
    w = min(100, len(s))
    rolling = np.convolve(s, np.ones(w) / w, mode="valid")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(eps, s, s=3, alpha=0.3, label="score")
    ax.plot(eps[w - 1 :], rolling, color="C3", lw=2, label=f"rolling mean ({w})")
    ax.set_xlabel("episode")
    ax.set_ylabel("apples eaten")
    ax.set_title(f"{metrics_path.parent.name}: record {int(s.max())}, last-{w} mean {rolling[-1]:.1f}")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def cmd_plot(args) -> None:
    run_dir = args.runs_dir / args.run
    out = run_dir / "progress.png"
    _write_plot(run_dir / "metrics.csv", out)
    print(f"wrote {out}")


# ------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="snake", description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)

    def run_arg(sp):
        sp.add_argument("--run", default="default", help="run name (directory under runs/)")

    def board_args(sp):
        sp.add_argument("--width", type=int, default=20)
        sp.add_argument("--height", type=int, default=20)

    t = sub.add_parser("train", help="train (or resume training) a DQN agent")
    run_arg(t)
    board_args(t)
    t.add_argument("--episodes", type=int, default=0, help="stop after N more episodes (0 = until Ctrl-C)")
    t.add_argument("--render", action="store_true", help="open a window; press V to toggle drawing")
    t.add_argument("--fps", type=int, default=60)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--gamma", type=float, default=0.95)
    t.add_argument("--eps-decay", type=int, default=60_000, help="env steps to anneal epsilon over")
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--threads", type=int, default=2, help="torch CPU threads (small nets prefer few)")
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--save-every", type=int, default=100, help="checkpoint every N episodes")
    t.add_argument("--no-buffer", action="store_true", help="don't store the replay buffer in checkpoints")
    t.set_defaults(func=cmd_train)

    w = sub.add_parser("watch", help="watch a trained agent play")
    run_arg(w)
    w.add_argument("--checkpoint", help="explicit .pt path (default: runs/<run>/best.pt)")
    w.add_argument("--fps", type=int, default=15)
    w.add_argument("--seed", type=int, default=None)
    w.set_defaults(func=cmd_watch)

    e = sub.add_parser("eval", help="benchmark a trained agent headlessly")
    run_arg(e)
    e.add_argument("--checkpoint")
    e.add_argument("--games", type=int, default=100)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(func=cmd_eval)

    pl = sub.add_parser("play", help="play Snake yourself")
    board_args(pl)
    pl.add_argument("--fps", type=int, default=10)
    pl.add_argument("--seed", type=int, default=None)
    pl.set_defaults(func=cmd_play)

    pt = sub.add_parser("plot", help="regenerate runs/<run>/progress.png")
    run_arg(pt)
    pt.set_defaults(func=cmd_plot)

    argv = sys.argv[1:] if argv is None else argv
    args = p.parse_args(argv)
    args.board_given = any(a.startswith(("--width", "--height")) for a in argv)
    args.func(args)


if __name__ == "__main__":
    main()
