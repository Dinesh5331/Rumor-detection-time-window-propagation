"""Build event-level propagation graphs by composing individual thread graphs saved by build_source_graphs.py."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx

sys.stdout.reconfigure(encoding="utf-8")

EVENTS = ("charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege")

COL_SOURCE    = "#FFD600"
COL_RUMOUR    = "#FF8A80"
COL_NONRUMOUR = "#B9F6CA"


# --------------- loading ---------------

def load_individual_graphs(event_graphs_dir: Path) -> list[nx.DiGraph]:
    # Read all GraphML files from individual_graphs/rumours/ and non-rumours/
    graphs = []
    for label in ("rumours", "non-rumours"):
        label_dir = event_graphs_dir / label
        if not label_dir.is_dir():
            continue
        for gml_file in sorted(label_dir.glob("*.graphml")):
            G = nx.read_graphml(str(gml_file))
            # Convert to DiGraph in case GraphML loaded as Graph
            graphs.append(nx.DiGraph(G))
    return graphs


# --------------- event graph construction ---------------

def build_event_graph(individual_graphs: list[nx.DiGraph]) -> nx.DiGraph:
    # Compose all individual graphs; composite IDs prevent node collisions
    if not individual_graphs:
        return nx.DiGraph()
    G_event = nx.compose_all(individual_graphs)
    # Remove any accidental cross-source edges
    cross = [(u, v) for u, v in G_event.edges()
             if G_event.nodes[u].get("source_tweet_id") != G_event.nodes[v].get("source_tweet_id")]
    G_event.remove_edges_from(cross)
    return G_event


# --------------- validation ---------------

def validate_event_graph(G_event: nx.DiGraph, individuals: list[nx.DiGraph]) -> dict:
    # Check node/edge counts match sum of individuals and no cross-source edges remain
    exp_nodes = sum(g.number_of_nodes() for g in individuals)
    exp_edges = sum(g.number_of_edges() for g in individuals)
    act_nodes = G_event.number_of_nodes()
    act_edges = G_event.number_of_edges()
    exp_ids   = set().union(*(g.nodes() for g in individuals))
    act_ids   = set(G_event.nodes())
    missing   = sorted(exp_ids - act_ids)
    extra     = sorted(act_ids - exp_ids)
    cross     = [(u, v) for u, v in G_event.edges()
                 if G_event.nodes[u].get("source_tweet_id") != G_event.nodes[v].get("source_tweet_id")]
    ok = (act_nodes == exp_nodes) and (act_edges == exp_edges) and not missing and not extra and not cross
    return {
        "expected_nodes": exp_nodes, "actual_nodes": act_nodes,
        "expected_edges": exp_edges, "actual_edges": act_edges,
        "missing_nodes": missing, "extra_nodes": extra,
        "cross_source_edges": len(cross),
        "weakly_connected_components": nx.number_weakly_connected_components(G_event),
        "validation_status": "PASS" if ok else "FAIL",
    }


# --------------- statistics ---------------

def event_stats(G_event: nx.DiGraph, individuals: list[nx.DiGraph]) -> dict:
    # Compute aggregate stats across all cascades
    cascade_sizes = [g.number_of_nodes() for g in individuals]
    rumour_count    = sum(1 for g in individuals
                          if any(d.get("label") == "rumours" for _, d in g.nodes(data=True)))
    nonrumour_count = len(individuals) - rumour_count
    n_source = sum(1 for _, d in G_event.nodes(data=True) if d.get("is_source") in (True, "True"))

    # Per-cascade max depth from source node
    depths = []
    for g in individuals:
        src = next((n for n, d in g.nodes(data=True) if d.get("is_source") in (True, "True")), None)
        if src and g.has_node(src):
            d = nx.single_source_shortest_path_length(g, src)
            depths.append(max(d.values()))
        else:
            depths.append(0)

    return {
        "total_threads": len(individuals),
        "rumour_cascades": rumour_count, "non_rumour_cascades": nonrumour_count,
        "total_nodes": G_event.number_of_nodes(), "total_edges": G_event.number_of_edges(),
        "source_nodes": n_source,
        "avg_cascade_size": round(sum(cascade_sizes) / max(len(cascade_sizes), 1), 4),
        "max_cascade_size": max(cascade_sizes) if cascade_sizes else 0,
        "avg_max_depth": round(sum(depths) / max(len(depths), 1), 4),
        "weakly_connected_components": nx.number_weakly_connected_components(G_event),
    }


# --------------- visualization ---------------

def visualize_event_graph(G_event: nx.DiGraph, event: str, out_path: Path,
                           max_cascades: int = 60) -> None:
    # Show up to max_cascades source cascades using spring layout, colour-coded by label
    if G_event.number_of_nodes() == 0:
        return

    # Collect source nodes and limit displayed cascades
    source_nodes = [n for n, d in G_event.nodes(data=True) if d.get("is_source") in (True, "True")]
    shown_sources = source_nodes[:max_cascades]
    shown_nodes: set = set()
    for src in shown_sources:
        shown_nodes.update(nx.single_source_shortest_path(G_event, src).keys())

    sub = G_event.subgraph(shown_nodes).copy()

    colours, sizes = [], []
    for n, d in sub.nodes(data=True):
        is_src = d.get("is_source") in (True, "True")
        lbl    = d.get("label", "")
        if is_src:
            colours.append(COL_SOURCE); sizes.append(500)
        elif lbl == "rumours":
            colours.append(COL_RUMOUR); sizes.append(80)
        else:
            colours.append(COL_NONRUMOUR); sizes.append(80)

    pos = nx.spring_layout(sub, seed=42, k=0.4)

    fig, ax = plt.subplots(figsize=(22, 16))
    nx.draw_networkx_edges(sub, pos, ax=ax, arrows=True, arrowstyle="-|>",
                           arrowsize=6, edge_color="#90A4AE", width=0.4,
                           connectionstyle="arc3,rad=0.03",
                           min_source_margin=6, min_target_margin=6)
    nx.draw_networkx_nodes(sub, pos, ax=ax, node_color=colours, node_size=sizes,
                           linewidths=0.5, edgecolors="#333333")
    # Label only source nodes to keep the image readable
    def _safe(s: str) -> str:
        return s.replace("\\", "").replace("$", r"\$").replace("_", " ").replace("^", "").replace("{", "").replace("}", "")
    src_labels = {n: _safe(textwrap.shorten(sub.nodes[n].get("text", "") or n.split("__")[0], 30, placeholder="..."))
                  for n in sub.nodes() if sub.nodes[n].get("is_source") in (True, "True")}
    nx.draw_networkx_labels(sub, pos, labels=src_labels, ax=ax, font_size=4, font_color="#1A237E")

    legend = [
        mpatches.Patch(color=COL_SOURCE,    label="Source tweet (root)"),
        mpatches.Patch(color=COL_RUMOUR,    label="Rumour reply"),
        mpatches.Patch(color=COL_NONRUMOUR, label="Non-rumour reply"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=7)
    shown_msg = f"showing {len(shown_sources)}/{len(source_nodes)} cascades" if len(source_nodes) > max_cascades else f"{len(source_nodes)} cascades"
    ax.set_title(f"Event graph: {event}  ({shown_msg}  |  nodes={sub.number_of_nodes()}  edges={sub.number_of_edges()})",
                 fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Event graph PNG saved: {out_path}")


# --------------- save helpers ---------------

def save_graphml(G: nx.DiGraph, out_path: Path) -> None:
    # GraphML already uses string node IDs from build_source_graphs.py
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(G, str(out_path))


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


# --------------- main pipeline ---------------

def process_event(graphs_root: Path, output_root: Path, event: str, visualize: bool) -> dict:
    event_graphs_dir = graphs_root / event / "individual_graphs"
    print(f"\n{event}: loading individual graphs from {event_graphs_dir} ...")

    individuals = load_individual_graphs(event_graphs_dir)
    print(f"  Loaded {len(individuals)} graphs")

    G_event = build_event_graph(individuals)
    report  = validate_event_graph(G_event, individuals)
    stats   = event_stats(G_event, individuals)

    out_dir = output_root / event
    save_graphml(G_event, out_dir / "event_graph" / f"{event}.graphml")

    if visualize:
        visualize_event_graph(G_event, event, out_dir / "event_graph" / f"{event}.png")

    val_fields = ["event", "expected_nodes", "actual_nodes", "expected_edges", "actual_edges",
                  "missing_nodes", "extra_nodes", "cross_source_edges",
                  "weakly_connected_components", "validation_status"]
    report["event"] = event
    write_csv([report], out_dir / "reports" / "event_validation.csv", val_fields)

    stat_fields = ["event", "total_threads", "rumour_cascades", "non_rumour_cascades",
                   "total_nodes", "total_edges", "source_nodes",
                   "avg_cascade_size", "max_cascade_size", "avg_max_depth",
                   "weakly_connected_components"]
    stats["event"] = event
    write_csv([stats], out_dir / "reports" / "event_statistics.csv", stat_fields)

    print(f"  Validation: {report['validation_status']}  "
          f"nodes={report['actual_nodes']}  edges={report['actual_edges']}  "
          f"components={report['weakly_connected_components']}")
    return {**stats, "event_validation": report["validation_status"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs-root",  type=Path, default=Path("pheme-nx-graphs"),
                        help="Root dir containing per-event individual_graphs/ (output of build_source_graphs.py)")
    parser.add_argument("--output-root",  type=Path, default=Path("pheme-nx-graphs"))
    parser.add_argument("--events", nargs="+", default=list(EVENTS), choices=list(EVENTS))
    parser.add_argument("--visualize", action="store_true", help="Save event-graph PNG")
    args = parser.parse_args()

    summaries = []
    for event in args.events:
        if not (args.graphs_root / event / "individual_graphs").is_dir():
            print(f"SKIP {event}: run build_source_graphs.py first"); continue
        s = process_event(args.graphs_root, args.output_root, event, args.visualize)
        summaries.append(s)

    if summaries:
        fields = ["event", "total_threads", "rumour_cascades", "non_rumour_cascades",
                  "total_nodes", "total_edges", "avg_cascade_size",
                  "max_cascade_size", "avg_max_depth", "event_validation"]
        write_csv(summaries, args.output_root / "all_events_summary.csv", fields)
        print(f"\nSummary saved to {args.output_root / 'all_events_summary.csv'}")
        for s in summaries:
            print(f"  {s['event']:25s}  threads={s['total_threads']:4d}  "
                  f"nodes={s['total_nodes']:6d}  val={s['event_validation']}")


if __name__ == "__main__":
    main()

