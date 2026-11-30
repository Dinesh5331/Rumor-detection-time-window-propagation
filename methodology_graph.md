# PHEME Dataset: Tweet Propagation Graph Construction Methodology

## 1. Introduction

The objective of this project is to construct directed tweet propagation graphs using the PHEME rumour dataset.

The dataset contains Twitter conversations collected during five breaking news events:

1. Charlie Hebdo
2. Ferguson
3. Germanwings Crash
4. Ottawa Shooting
5. Sydney Siege

Each event contains two categories:

- Rumours
- Non-rumours

Each category contains multiple source-tweet directories. Every directory contains the original source tweet and its associated reactions.

The proposed methodology constructs propagation graphs at two levels:

1. **Source-tweet-level graph:** A separate propagation graph for every source tweet.
2. **Event-level graph:** A combined graph containing all individual propagation graphs belonging to an event.

The construction process preserves the original reply relationships, source-tweet associations and rumour annotations.

---

## 2. Understanding the Dataset Structure

The PHEME dataset follows this directory structure:

    PHEME/
        Charlie_Hebdo/
            rumours/
                source_tweet_1/
                    source-tweet/
                        tweet.json
                    reactions/
                        reaction_1.json
                        reaction_2.json

                source_tweet_2/
                    source-tweet/
                    reactions/

            non-rumours/
                source_tweet_3/
                    source-tweet/
                    reactions/

        Ferguson/
            rumours/
            non-rumours/

        Germanwings_Crash/
            rumours/
            non-rumours/

        Ottawa_Shooting/
            rumours/
            non-rumours/

        Sydney_Siege/
            rumours/
            non-rumours/

### 2.1 Source Tweet

The source tweet is the original tweet that initiates a conversation.

It acts as the root node of its propagation graph.

### 2.2 Reactions

The reactions directory contains tweets responding to the source tweet and potentially to other reactions.

Each reaction may contain information identifying the tweet to which it replies.

Important tweet attributes include:

- `id`
- `text`
- `created_at`
- `user`
- `in_reply_to_status_id`
- `in_reply_to_user_id`
- `in_reply_to_screen_name`

The most important attribute for constructing propagation edges is `in_reply_to_status_id`.

---

## 3. Graph Representation

Represent each propagation graph as a directed graph:

G = (V, E)

Where:

- V represents the set of tweet nodes.
- E represents the set of directed reply relationships.

Every node represents a tweet.

Every directed edge (u, v) indicates that tweet v is a reply to tweet u.

The source tweet acts as the root of its propagation cascade.

### 3.1 Node Identification Strategy: Composite Node Identifiers

Use Approach A: Composite Node Identifiers.

Instead of using the original tweet ID directly as the NetworkX node identifier, construct a composite identifier:

    node_id = (source_tweet_id, tweet_id)

For example:

    Source tweet S1 = 100

    Nodes:
    (100, 100)
    (100, 101)
    (100, 102)

For another source tweet S2 = 200:

    Nodes:
    (200, 200)
    (200, 101)
    (200, 201)

Even though tweet ID 101 appears in both directories, the composite identifiers are different.

This prevents NetworkX from accidentally merging nodes belonging to different source-tweet cascades.

### 3.2 Node Attributes

Each node should preserve the following attributes:

| Attribute | Description |
|---|---|
| tweet_id | Original Twitter tweet ID |
| source_tweet_id | ID of the source tweet |
| text | Tweet content |
| created_at | Tweet creation timestamp |
| user_id | Author's user ID |
| is_source | Whether the tweet is the original source |
| tweet_type | Source or reaction |
| event | Breaking news event |
| label | Rumour or non-rumour |

The composite identifier is used as the NetworkX node key, while the original tweet ID remains available as a node attribute.

---

## 4. Phase 1: Individual Source-Tweet Propagation Graph Construction

A separate propagation graph must be constructed for every source-tweet directory.

### 4.1 Input

For every source-tweet directory:

1. Read the source tweet JSON.
2. Read all available reaction JSON files.
3. Extract the required tweet attributes.
4. Store the original tweet IDs and reply relationships.

Normalize tweet IDs into strings before comparing them to avoid differences between integer and string representations.

### 4.2 Node Creation

Create a directed graph using NetworkX:

    G = nx.DiGraph()

Create the source node first.

For every reaction, create a node using its composite identifier.

Example:

    Source ID = 100

    G.add_node(
        ("100", "100"),
        tweet_id="100",
        source_tweet_id="100",
        is_source=True
    )

For a reaction with tweet ID 101:

    G.add_node(
        ("100", "101"),
        tweet_id="101",
        source_tweet_id="100",
        is_source=False
    )

Repeat this process for all reactions.

Each unique tweet within the source directory must appear exactly once in the graph.

### 4.3 Edge Construction

For every reaction tweet, inspect its `in_reply_to_status_id`.

Apply the following rules.

**Rule 1: Direct reply to the source tweet**

If:

    reaction.in_reply_to_status_id == source_tweet_id

Create:

    Source → Reaction

**Rule 2: Reply to another reaction**

If the parent tweet ID matches another reaction available within the same source-tweet directory, create:

    Parent Reaction → Child Reaction

For example:

    Source (100)
       |
    Reaction (101)
       |
    Reaction (102)

**Rule 3: Missing parent tweet**

If the parent tweet is not available in the source tweet or reaction records:

- Do not create an artificial edge.
- Record the child tweet ID.
- Record its missing parent ID.
- Mark the relationship as unresolved.

Do not automatically attach unresolved reactions to the source tweet.

**Rule 4: Cross-source parent**

If a parent tweet is found in another source-tweet directory but is not present in the current cascade, do not connect the two individual graphs.

Record the relationship for further investigation.

### 4.4 Important Edge Construction Constraint

When creating an edge, use composite identifiers for both parent and child.

For example:

    parent_node = (source_id, parent_tweet_id)

    child_node = (source_id, child_tweet_id)

    G.add_edge(parent_node, child_node)

Before adding the edge, verify that both nodes exist in the current graph.

This ensures that every edge remains within its corresponding source-tweet cascade.

### 4.5 Individual Graph Validation

After constructing each graph, perform the following checks:

1. The source tweet must exist.
2. Every unique source and reaction tweet must have a node.
3. No duplicate composite node identifiers should exist.
4. Every edge must represent a valid reply relationship.
5. No self-loops should exist.
6. No cycles should exist in the reply structure.
7. Unresolved parent relationships must be recorded.

---

## 5. Phase 2: Individual Graph Node-Count Validation

An important requirement is to verify whether the number of nodes in each constructed graph equals the number of unique tweets available in its corresponding source-tweet directory.

For every source tweet:

    Expected Nodes =
        Number of Unique Source Tweets
        + Number of Unique Reactions

Since each directory contains one source tweet:

    Expected Nodes = 1 + Unique Reactions

Validation condition:

    G.number_of_nodes() == Expected Nodes

However, matching the node count alone is insufficient.

Also compare the actual tweet identities.

Let:

    Expected IDs = Set of all source and reaction tweet IDs

    Actual IDs = Set of tweet_id attributes in graph nodes

Verify:

    Expected IDs == Actual IDs

This identifies:

- Missing tweet nodes.
- Unexpected tweet nodes.
- Duplicate records.
- Incorrect node assignments.

Generate an individual graph validation report.

Suggested columns:

| Column | Description |
|---|---|
| event | Event name |
| category | Rumour/non-rumour |
| source_tweet_id | Source tweet ID |
| expected_nodes | Unique tweets in original directory |
| actual_nodes | Nodes in constructed graph |
| missing_nodes | Missing tweet IDs |
| extra_nodes | Unexpected tweet IDs |
| edge_count | Number of constructed edges |
| unresolved_replies | Number of unresolved parents |
| validation_status | PASS/FAIL |

A graph passes completeness validation only if its expected and actual node identities match.

---

## 6. Phase 3: Event-Level Propagation Graph Construction

After constructing all individual source-tweet graphs, combine them into one graph for each breaking news event.

For example, the Charlie Hebdo event graph should contain all source tweets and their corresponding reactions from both rumour and non-rumour categories.

### 6.1 Event Graph Construction Strategy

Use the disjoint union of individual source-tweet graphs.

Let:

    G1, G2, G3, ..., Gn

represent the individual propagation graphs belonging to an event.

The event-level graph is:

    G_event = G1 ∪ G2 ∪ G3 ∪ ... ∪ Gn

The union must preserve all individual nodes and edges without introducing relationships between independent conversations.

### 6.2 Implementation

Use NetworkX graph composition or disjoint union with composite node identifiers.

For example:

    G_event = nx.compose_all(individual_graphs)

Because the node identifiers are composite:

    (source_tweet_id, tweet_id)

nodes belonging to different source-tweet cascades will not accidentally collapse when graphs are combined.

### 6.3 Event-Level Graph Structure

Example:

    Charlie Hebdo Event Graph

    Cascade 1:

        S1
       /  \
      R1  R2
      |
      R3

    Cascade 2:

        S2
       /  \
      R4  R5

    Cascade 3:

        S3
       |
      R6

Each source tweet maintains its own independent propagation cascade.

The event graph contains multiple roots.

There must not be artificial edges between different source-tweet cascades.

### 6.4 Source Isolation Constraint

Every node must retain its original `source_tweet_id` attribute.

Before creating any edge, verify:

    parent.source_tweet_id == child.source_tweet_id

Only create an edge when both nodes belong to the same source-tweet cascade.

This prevents accidental connections between independent conversations.

---

## 7. Phase 4: Event-Level Graph Validation

After constructing the event-level graph, verify that it preserves all individual graph nodes and edges.

### 7.1 Node-Count Validation

Calculate:

    Expected Event Nodes =
        Sum of nodes in all individual graphs

    Actual Event Nodes =
        G_event.number_of_nodes()

Validation condition:

    Expected Event Nodes == Actual Event Nodes

Mathematically:

    |V(G_event)| = Σ |V(G_i)|

### 7.2 Edge-Count Validation

Similarly:

    Expected Event Edges =
        Sum of edges in all individual graphs

    Actual Event Edges =
        G_event.number_of_edges()

Validation condition:

    Expected Event Edges == Actual Event Edges

Mathematically:

    |E(G_event)| = Σ |E(G_i)|

### 7.3 Event-Level Tweet Identity Validation

Construct the expected set of composite node identifiers:

    Expected Nodes =
        Union of all individual graph node identifiers

Compare this against the actual event graph node identifiers:

    Expected Nodes == Actual Nodes

This verifies that all individual graph nodes are preserved during merging.

### 7.4 Event-Level Structural Validation

Additionally verify:

1. All source tweets are present.
2. All reaction tweets are preserved.
3. No duplicate composite identifiers exist.
4. No cross-source edges exist.
5. No unexpected edges are introduced.
6. All node attributes are preserved.
7. The number of connected components is consistent with the individual graph structures.

Generate an event-level validation report containing:

| Column | Description |
|---|---|
| event | Event name |
| expected_nodes | Sum of individual graph nodes |
| actual_nodes | Event graph nodes |
| expected_edges | Sum of individual graph edges |
| actual_edges | Event graph edges |
| missing_nodes | Missing composite identifiers |
| extra_nodes | Unexpected composite identifiers |
| cross_source_edges | Invalid cross-cascade edges |
| validation_status | PASS/FAIL |

---

## 8. Phase 5: Graph Statistics and Feature Extraction

After successful graph construction and validation, calculate graph-level statistics.

### 8.1 Individual Source-Tweet Graph Statistics

Calculate:

1. Number of nodes.
2. Number of edges.
3. Number of direct replies to the source tweet.
4. Maximum propagation depth.
5. Average propagation depth.
6. Maximum out-degree.
7. Average out-degree.
8. Number of connected components.
9. Number of unresolved reactions.

### 8.2 Event-Level Graph Statistics

Calculate:

1. Total number of source tweets.
2. Total number of reaction tweets.
3. Total number of nodes.
4. Total number of edges.
5. Average cascade size.
6. Maximum cascade size.
7. Average propagation depth across cascades.
8. Number of rumour cascades.
9. Number of non-rumour cascades.

For propagation depth, calculate the depth within each source-tweet cascade rather than treating the event-level graph as one tree.

### 8.3 Rumour vs Non-Rumour Analysis

Compare the graph statistics between rumours and non-rumours.

Potential features for rumour detection include:

- Cascade size.
- Propagation depth.
- Branching factor.
- Maximum out-degree.
- Average out-degree.
- Number of direct source replies.
- Propagation duration.

These features can later be used for traditional machine learning or graph neural network experiments.

---

## 9. Phase 6: Graph Storage and Visualization

Use NetworkX for graph construction and analysis.

Recommended storage formats:

- GraphML: Preserves graph structure and node/edge attributes.
- CSV: Stores graph statistics and validation reports.
- JSON: Stores additional metadata if required.

Suggested output structure:

    output/
        Charlie_Hebdo/
            individual_graphs/
                rumours/
                non-rumours/

            event_graph/
                Charlie_Hebdo.graphml

            reports/
                individual_validation.csv
                event_validation.csv
                graph_statistics.csv

        Ferguson/
            individual_graphs/
                rumours/
                non-rumours/

            event_graph/
                Ferguson.graphml

            reports/

        Germanwings_Crash/
            individual_graphs/
            event_graph/
            reports/

        Ottawa_Shooting/
            individual_graphs/
            event_graph/
            reports/

        Sydney_Siege/
            individual_graphs/
            event_graph/
            reports/

For visualization, use Gephi or PyVis.

Generate individual cascade visualizations and event-level visualizations.

---

## 10. Proposed Implementation Architecture

Divide the implementation into independent functions.

### Function 1: Read Source Tweet

    read_source_tweet(source_path)

Responsibilities:
- Read source tweet JSON.
- Extract tweet ID and metadata.
- Return source tweet information.

### Function 2: Read Reactions

    read_reactions(reactions_path)

Responsibilities:
- Read all reaction JSON files.
- Extract tweet IDs and reply relationships.
- Return reaction records.

### Function 3: Build Individual Propagation Graph

    build_source_graph(source_tweet, reactions, event, label)

Responsibilities:
- Create a directed NetworkX graph.
- Generate composite node identifiers.
- Add source and reaction nodes.
- Construct reply edges.
- Record unresolved parent relationships.
- Return the individual graph.

### Function 4: Validate Individual Graph

    validate_source_graph(graph, source_tweet, reactions)

Responsibilities:
- Compare expected and actual node counts.
- Compare tweet ID sets.
- Identify missing and unexpected nodes.
- Validate graph structure.
- Return a validation report.

### Function 5: Build Event-Level Graph

    build_event_graph(individual_graphs)

Responsibilities:
- Combine all individual graphs.
- Preserve composite node identifiers.
- Preserve node and edge attributes.
- Prevent cross-source connections.
- Return the event-level graph.

### Function 6: Validate Event Graph

    validate_event_graph(event_graph, individual_graphs)

Responsibilities:
- Compare expected and actual node counts.
- Compare expected and actual edge counts.
- Verify composite node identities.
- Detect cross-source edges.
- Return an event-level validation report.

### Function 7: Calculate Graph Statistics

    calculate_graph_statistics(graph)

Responsibilities:
- Calculate graph-level features.
- Calculate propagation depth.
- Calculate cascade size and degree statistics.
- Return the statistics.

### Function 8: Save Graphs and Reports

    save_graphs_and_reports(graphs, reports, output_path)

Responsibilities:
- Save individual graphs.
- Save event-level graphs.
- Export validation reports.
- Export graph statistics.

---

## 11. Overall Workflow

The complete pipeline follows this sequence:

1. Load the PHEME dataset.
2. Iterate through each breaking news event.
3. Iterate through rumours and non-rumours.
4. Identify each source-tweet directory.
5. Read the source tweet and reactions.
6. Construct an individual propagation graph.
7. Validate individual graph completeness.
8. Save the individual graph and validation report.
9. Repeat for every source-tweet directory.
10. Combine all individual graphs belonging to the event.
11. Validate the event-level graph.
12. Calculate graph statistics.
13. Save the event graph and reports.
14. Repeat for all five events.

---

## 12. Final Expected Deliverables

The completed pipeline should generate:

1. Individual propagation graphs for every source tweet.
2. Five event-level propagation graphs.
3. Separate rumour and non-rumour graph collections.
4. Individual graph node-count validation reports.
5. Event-level graph node-count and edge-count validation reports.
6. Missing-parent and duplicate-ID reports.
7. Graph-level statistical feature datasets.
8. Graph visualizations.

---

## 13. Important Design Decisions

The following decisions must be maintained throughout the implementation:

**Decision 1: Directed graphs**

Use `nx.DiGraph()` because reply relationships have direction.

**Decision 2: Composite node identifiers**

Use `(source_tweet_id, tweet_id)` as the NetworkX node identifier to prevent accidental node merging across independent source-tweet cascades.

**Decision 3: Actual reply relationships**

Use `in_reply_to_status_id` to construct edges instead of assuming every reaction directly replies to the source tweet.

**Decision 4: Source isolation**

Do not connect different source-tweet cascades artificially.

**Decision 5: Missing parents**

Record unresolved relationships instead of inventing edges.

**Decision 6: Two-level validation**

Validate individual graphs and event-level graphs independently.

**Decision 7: Identity-based validation**

Matching node counts is not enough. Compare the actual tweet IDs and composite node identifiers.

**Decision 8: Preserve original metadata**

Keep original tweet IDs, source tweet IDs, event names, labels and tweet attributes.

**Decision 9: Duplicate tweet investigation**

If the same original tweet ID occurs in multiple source directories, flag it for investigation. Composite identifiers prevent accidental merging, but do not establish that the underlying records represent different real tweets.

---

## 14. Conclusion

This methodology establishes a two-level graph construction pipeline for the PHEME rumour dataset.

At the first level, individual source-tweet propagation graphs represent the actual reply relationships within each conversation.

At the second level, the individual graphs are combined into event-level graphs using composite node identifiers, preserving independent propagation cascades.

Completeness and integrity are verified at both levels through node-count validation, edge-count validation, tweet identity comparison and structural checks.

The resulting graphs can subsequently be used for propagation analysis, graph feature extraction and rumour detection using machine learning and graph neural networks.