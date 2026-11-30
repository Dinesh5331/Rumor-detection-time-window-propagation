"""Build one directed propagation graph per PHEME source tweet, save GraphML + tree PNG."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding="utf-8")

EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")
LABELS = ("rumours", "non-rumours")

# Node colours
COL_SOURCE     = "#FFD600"
COL_RUMOUR     = "#FF8A80"
COL_NONRUMOUR  = "#B9F6CA"
COL_ORPHAN     = "#CFD8DC"


# --------------- data loading ---------------

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_source_tweet(thread_dir: Path) -> dict:
    # Read the single source-tweet JSON from source-tweet/
    files = sorted((thread_dir / "source-tweet").glob("*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected 1 source file in {thread_dir}, got {len(files)}")
    raw = load_json(files[0])
    return _parse_tweet(raw, is_source=True)


def read_reactions(thread_dir: Path) -> list[dict]:
    # Read all reaction JSONs from reactions/
    r_dir = thread_dir / "reactions"
    if not r_dir.is_dir():
        return []
    return [_parse_tweet(load_json(p), is_source=False) for p in sorted(r_dir.glob("*.json"))]


def _parse_tweet(raw: dict, is_source: bool) -> dict:
    # Extract and normalise tweet fields to strings
    tid = str(raw.get("id_str") or raw.get("id", "")).strip()
    user = raw.get("user") or {}
    uid = str(user.get("id_str") or user.get("id", "")).strip()
    reply_raw = raw.get("in_reply_to_status_id_str") or raw.get("in_reply_to_status_id")
    reply = str(reply_raw).strip() if reply_raw and str(reply_raw).strip() not in ("", "None", "0") else None
    return {
        "tweet_id": tid, "text": raw.get("text", ""),
        "created_at": raw.get("created_at", ""), "user_id": uid,
        "in_reply_to_status_id": reply, "is_source": is_source,
    }


# --------------- graph construction ---------------

def build_graph(source: dict, reactions: list[dict], event: str, label: str) -> tuple[nx.DiGraph, list[dict]]:
    # Build directed graph with composite (source_id, tweet_id) node keys
    G = nx.DiGraph()
    sid = source["tweet_id"]
    src_node = (sid, sid)

    G.add_node(src_node, tweet_id=sid, source_tweet_id=sid, text=source["text"],
               created_at=source["created_at"], user_id=source["user_id"],
               is_source=True, tweet_type="source", event=event, label=label)

    seen: dict[str, dict] = {sid: source}
    for r in reactions:
        rid = r["tweet_id"]
        if rid in seen:
            continue
        seen[rid] = r
        G.add_node((sid, rid), tweet_id=rid, source_tweet_id=sid, text=r["text"],
                   created_at=r["created_at"], user_id=r["user_id"],
                   is_source=False, tweet_type="reaction", event=event, label=label)

    unresolved = []
    for r in reactions:
        rid = r["tweet_id"]
        parent_id = r["in_reply_to_status_id"] or sid
        child_node  = (sid, rid)
        parent_node = (sid, parent_id)
        if G.has_node(parent_node):
            G.add_edge(parent_node, child_node)
        else:
            # Rule 3/4: parent missing from this cascade
            unresolved.append({"child_tweet_id": rid, "missing_parent_id": parent_id})

    return G, unresolved


# --------------- validation ---------------

def validate_graph(G: nx.DiGraph, source: dict, reactions: list[dict], unresolved: list[dict]) -> dict:
    # Compare expected vs actual node IDs and check structural properties
    sid = source["tweet_id"]
    expected_ids = {sid} | {r["tweet_id"] for r in reactions}
    actual_ids   = {G.nodes[n]["tweet_id"] for n in G.nodes()}
    missing = sorted(expected_ids - actual_ids)
    extra   = sorted(actual_ids - expected_ids)
    has_cycle = not nx.is_directed_acyclic_graph(G)
    self_loops = len(list(nx.selfloop_edges(G)))
    ok = (not missing) and (not extra) and (not has_cycle) and (not self_loops)
    return {
        "source_tweet_id": sid,
        "expected_nodes": len(expected_ids), "actual_nodes": G.number_of_nodes(),
        "edge_count": G.number_of_edges(), "unresolved_replies": len(unresolved),
        "missing_nodes": missing, "extra_nodes": extra,
        "has_cycle": has_cycle, "self_loops": self_loops,
        "validation_status": "PASS" if ok else "FAIL",
    }


# --------------- statistics ---------------

def graph_stats(G: nx.DiGraph, sid: str) -> dict:
    # Compute propagation depth, degree stats, components from BFS
    src = (sid, sid)
    depths = list(nx.single_source_shortest_path_length(G, src).values()) if G.has_node(src) else [0]
    direct = G.out_degree(src) if G.has_node(src) else 0
    out_degs = [G.out_degree(n) for n in G.nodes()] or [0]
    return {
        "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "direct_replies": direct,
        "max_depth": max(depths), "avg_depth": round(sum(depths) / max(len(depths), 1), 4),
        "max_out_degree": max(out_degs), "avg_out_degree": round(sum(out_degs) / max(len(out_degs), 1), 4),
        "weakly_connected_components": nx.number_weakly_connected_components(G),
    }


# --------------- visualization ---------------

def _bfs_layout(G: nx.DiGraph, root) -> dict:
    # Assign (x, y) positions level-by-level using BFS
    levels: dict = {root: 0}
    queue = deque([root])
    visited = {root}
    while queue:
        node = queue.popleft()
        for child in G.successors(node):
            if child not in visited:
                visited.add(child)
                levels[child] = levels[node] + 1
                queue.append(child)
    orphan_y = (max(levels.values()) + 2) if levels else 2
    for n in G.nodes():
        if n not in levels:
            levels[n] = orphan_y
    by_level: dict[int, list] = {}
    for n, lv in levels.items():
        by_level.setdefault(lv, []).append(n)
    pos = {}
    for lv, nodes in sorted(by_level.items()):
        xs = [i * 2.0 - (len(nodes) - 1) for i in range(len(nodes))]
        for n, x in zip(nodes, xs):
            pos[n] = (x, -lv * 1.5)
    return pos


def visualize_graph(G: nx.DiGraph, sid: str, label: str, event: str, out_path: Path) -> None:
    # Render propagation tree as a top-down PNG with colour-coded nodes
    if G.number_of_nodes() == 0:
        return
    root = (sid, sid) if G.has_node((sid, sid)) else next(iter(G.nodes()))
    reachable = set(nx.single_source_shortest_path(G, root).keys())
    pos = _bfs_layout(G, root)

    colours, sizes = [], []
    for n in G.nodes():
        attrs = G.nodes[n]
        if attrs.get("is_source"):
            colours.append(COL_SOURCE); sizes.append(700)
        elif n not in reachable:
            colours.append(COL_ORPHAN); sizes.append(300)
        elif label == "rumours":
            colours.append(COL_RUMOUR); sizes.append(350)
        else:
            colours.append(COL_NONRUMOUR); sizes.append(350)

    n_nodes = G.number_of_nodes()
    w = max(8, min(36, n_nodes * 0.45))
    depth = max(p[1] for p in pos.values()) - min(p[1] for p in pos.values()) if pos else 2
    h = max(5, min(28, abs(depth) + 3))

    fig, ax = plt.subplots(figsize=(w, h))
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowstyle="-|>",
                           arrowsize=10, edge_color="#546E7A", width=0.8,
                           connectionstyle="arc3,rad=0.04",
                           min_source_margin=12, min_target_margin=12)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colours, node_size=sizes,
                           linewidths=0.8, edgecolors="#333333")
    def _safe(s: str) -> str:
        # Escape characters that break matplotlib's mathtext parser
        return s.replace("\\", "").replace("$", r"\$").replace("_", " ").replace("^", "").replace("{", "").replace("}", "")
    labels = {n: _safe(textwrap.shorten(G.nodes[n].get("text", "") or n[1], 35, placeholder="...")) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=5, font_color="#1A237E",
                            verticalalignment="bottom")
    legend = [
        mpatches.Patch(color=COL_SOURCE,    label="Source tweet"),
        mpatches.Patch(color=COL_RUMOUR,    label="Rumour reply"),
        mpatches.Patch(color=COL_NONRUMOUR, label="Non-rumour reply"),
        mpatches.Patch(color=COL_ORPHAN,    label="Orphan (missing parent)"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=6, framealpha=0.85)
    ax.set_title(f"{event} | {label} | {sid}  (nodes={n_nodes}, edges={G.number_of_edges()})", fontsize=7)
    ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------- save helpers ---------------

def save_graphml(G: nx.DiGraph, out_path: Path) -> None:
    # Convert composite tuple node keys to "SID__TID" strings for GraphML compatibility
    G_out = nx.DiGraph()
    for n, attrs in G.nodes(data=True):
        G_out.add_node(f"{n[0]}__{n[1]}", **attrs)
    for u, v in G.edges():
        G_out.add_edge(f"{u[0]}__{u[1]}", f"{v[0]}__{v[1]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(G_out, str(out_path))


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


# --------------- main pipeline ---------------

def process_event(event_dir: Path, output_root: Path, visualize: bool) -> None:
    event = event_dir.name
    out_dir = output_root / event
    val_rows, stat_rows, unresolved_all = [], [], []

    for label in LABELS:
        label_dir = event_dir / label
        if not label_dir.is_dir():
            continue
        for thread_dir in sorted(p for p in label_dir.iterdir() if p.is_dir()):
            try:
                source = read_source_tweet(thread_dir)
            except ValueError as e:
                print(f"  SKIP {thread_dir.name}: {e}"); continue

            reactions = read_reactions(thread_dir)
            G, unresolved = build_graph(source, reactions, event, label)

            report = validate_graph(G, source, reactions, unresolved)
            report["event"] = event; report["category"] = label
            val_rows.append(report)

            stats = graph_stats(G, source["tweet_id"])
            stat_rows.append({"event": event, "category": label,
                               "source_tweet_id": source["tweet_id"], **stats,
                               "unresolved_replies": len(unresolved)})

            for ur in unresolved:
                unresolved_all.append({"event": event, "category": label,
                                        "source_tweet_id": source["tweet_id"], **ur})

            base = out_dir / "individual_graphs" / label / source["tweet_id"]
            save_graphml(G, base.with_suffix(".graphml"))
            if visualize:
                visualize_graph(G, source["tweet_id"], label, event, base.with_suffix(".png"))

    # Save reports
    val_fields = ["event", "category", "source_tweet_id", "expected_nodes", "actual_nodes",
                  "edge_count", "unresolved_replies", "missing_nodes", "extra_nodes",
                  "has_cycle", "self_loops", "validation_status"]
    stat_fields = ["event", "category", "source_tweet_id", "nodes", "edges",
                   "direct_replies", "max_depth", "avg_depth",
                   "max_out_degree", "avg_out_degree",
                   "weakly_connected_components", "unresolved_replies"]
    write_csv(val_rows,  out_dir / "reports" / "individual_validation.csv", val_fields)
    write_csv(stat_rows, out_dir / "reports" / "graph_statistics.csv",     stat_fields)

    rp = out_dir / "reports" / "unresolved_parents.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    with rp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(unresolved_all, f, ensure_ascii=False, indent=2)

    passed = sum(1 for r in val_rows if r["validation_status"] == "PASS")
    print(f"{event}: {len(val_rows)} threads  PASS={passed}  FAIL={len(val_rows)-passed}  "
          f"unresolved={len(unresolved_all)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("pheme-rnr-dataset"))
    parser.add_argument("--output-root",  type=Path, default=Path("pheme-nx-graphs"))
    parser.add_argument("--events", nargs="+", default=list(EVENTS), choices=list(EVENTS))
    parser.add_argument("--visualize", action="store_true", help="Save tree PNG for each thread")
    args = parser.parse_args()

    for event in args.events:
        event_dir = args.dataset_root / event
        if not event_dir.is_dir():
            print(f"SKIP: {event_dir} not found"); continue
        process_event(event_dir, args.output_root, args.visualize)


if __name__ == "__main__":
    main()

