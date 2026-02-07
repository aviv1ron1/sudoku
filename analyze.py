"""Analyze a training JSONL log and print a summary."""

import json
import sys
from collections import deque
from pathlib import Path


def aggregate_episodes(path: str):
    episodes = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            step = json.loads(line)
            ep = step["episode"]
            if ep not in episodes:
                episodes[ep] = {
                    "episode": ep,
                    "total_reward": 0.0,
                    "correct": 0,
                    "wrong": 0,
                    "solved": False,
                    "difficulty": step["difficulty"],
                    "epsilon": step["epsilon"],
                    "steps": 0,
                }
            d = episodes[ep]
            d["total_reward"] += step["reward"]
            d["steps"] += 1
            if step["correct"]:
                d["correct"] += 1
            else:
                d["wrong"] += 1
            if step["solved"]:
                d["solved"] = True

    result = sorted(episodes.values(), key=lambda e: e["episode"])
    for ep in result:
        total = ep["correct"] + ep["wrong"]
        ep["accuracy"] = ep["correct"] / total if total > 0 else 0.0
    return result


def rolling_solve_rate(episodes, window=10):
    buf = deque(maxlen=window)
    rates = []
    for ep in episodes:
        buf.append(ep["solved"])
        rates.append(sum(buf) / len(buf))
    return rates


def analyze(path: str):
    episodes = aggregate_episodes(path)
    n = len(episodes)
    if n == 0:
        return "No episodes found."

    lines = []
    lines.append(f"=== Training Summary: {path} ===")
    lines.append(f"Episodes: {n}")
    total_steps = sum(e["steps"] for e in episodes)
    lines.append(f"Total steps: {total_steps}")
    lines.append("")

    # Solve stats
    solved_eps = [e for e in episodes if e["solved"]]
    lines.append(f"Episodes solved: {len(solved_eps)} / {n} ({len(solved_eps)/n*100:.1f}%)")
    if solved_eps:
        first = solved_eps[0]["episode"]
        last = solved_eps[-1]["episode"]
        lines.append(f"  First solve: episode {first}")
        lines.append(f"  Last solve: episode {last}")
    lines.append("")

    # Rolling solve rate at key points
    rates = rolling_solve_rate(episodes, window=50)
    lines.append("Solve rate (rolling window=50):")
    for i in [49, 99, 199, 499, 999, n - 1]:
        if i < n:
            lines.append(f"  Episode {episodes[i]['episode']:>5}: {rates[i]*100:5.1f}%")
    lines.append("")

    # Accuracy trend
    def avg_accuracy(eps):
        return sum(e["accuracy"] for e in eps) / len(eps) if eps else 0

    bucket = min(100, n // 2) if n > 1 else n
    lines.append(f"Accuracy (avg over {bucket}-episode buckets):")
    lines.append(f"  First {bucket}: {avg_accuracy(episodes[:bucket])*100:.1f}%")
    lines.append(f"  Last  {bucket}: {avg_accuracy(episodes[-bucket:])*100:.1f}%")
    lines.append("")

    # Reward trend
    def avg_reward(eps):
        return sum(e["total_reward"] for e in eps) / len(eps) if eps else 0

    lines.append(f"Total reward (avg over {bucket}-episode buckets):")
    lines.append(f"  First {bucket}: {avg_reward(episodes[:bucket]):.2f}")
    lines.append(f"  Last  {bucket}: {avg_reward(episodes[-bucket:]):.2f}")
    lines.append("")

    # Difficulty / curriculum
    difficulties = [e["difficulty"] for e in episodes]
    lines.append(f"Difficulty: started at {difficulties[0]}, ended at {difficulties[-1]}")
    unique = sorted(set(difficulties))
    if len(unique) > 1:
        lines.append(f"  Difficulty levels seen: {unique}")
    else:
        lines.append(f"  (never changed)")
    lines.append("")

    # Epsilon
    lines.append(f"Epsilon: started at {episodes[0]['epsilon']:.4f}, ended at {episodes[-1]['epsilon']:.4f}")
    lines.append("")

    # Per-episode table for last 20
    lines.append(f"Last 20 episodes:")
    lines.append(f"  {'Ep':>5} {'Steps':>5} {'Reward':>8} {'Acc':>6} {'Solved':>6} {'Clues':>5} {'Eps':>6}")
    for ep in episodes[-20:]:
        lines.append(
            f"  {ep['episode']:>5} {ep['steps']:>5} {ep['total_reward']:>8.1f} "
            f"{ep['accuracy']*100:>5.1f}% {'yes' if ep['solved'] else 'no':>6} "
            f"{ep['difficulty']:>5} {ep['epsilon']:>6.4f}"
        )

    return "\n".join(lines)


def find_latest_log(directory="logs"):
    """Find the most recently modified .jsonl file in directory."""
    logs = sorted(Path(directory).glob("train_*.jsonl"), key=lambda p: p.stat().st_mtime)
    if logs:
        return str(logs[-1])
    # Fall back to old name
    fallback = Path(directory) / "train.jsonl"
    if fallback.exists():
        return str(fallback)
    return None


if __name__ == "__main__":
    log_path = sys.argv[1] if len(sys.argv) > 1 else find_latest_log()
    if not log_path:
        print("No log files found in logs/")
        sys.exit(1)
    output_path = str(Path(log_path).with_suffix(".txt"))

    summary = analyze(log_path)
    print(summary)

    Path(output_path).write_text(summary + "\n")
    print(f"\nSaved to {output_path}")
