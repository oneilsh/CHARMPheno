# spark_vi.dag

Label-DAG mechanics for the DAG-gated model: parsing a user's DAG, learning the node
set from labelled documents, the topic-block layout, and graph operations.

::: spark_vi.dag.parse_dag

::: spark_vi.dag.fit_node_set

::: spark_vi.dag.count_support

::: spark_vi.dag.count_support_spark

::: spark_vi.dag.learn_node_set

::: spark_vi.dag.drop_nodes

::: spark_vi.dag.NodeSet

::: spark_vi.dag.ParsedDag

::: spark_vi.dag.DagLayout

## Graph operations

::: spark_vi.dag.ops
    options:
      show_root_heading: false
      members: [ancestor_closure, children_and_min_depth, closure_matrix, descendants,
                nearest_kept_ancestors, nearest_kept_parents, parent_adjacency,
                parents_over_range, transitive_reduction_parents]
