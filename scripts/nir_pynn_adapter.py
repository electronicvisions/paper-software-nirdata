from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import nir
from nir import (NIRGraphData, NIRNodeData, EventData, TimeGriddedData)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ConversionConfig:
    """
    Configuration for NIR -> PyNN conversion.
    """

    pynn: Any

    # Standard PyNN cell type used for CubaLIF.
    cell_type: str = "IF_curr_exp"

    # NIR seconds -> PyNN milliseconds.
    time_scale: float = 1000.0

    # NIR resistance -> MOhm.
    resistance_scale: float = 1.0

    # Optional PyNN population-label prefix.
    population_prefix: str = ""


# ============================================================================
# Converted network
# ============================================================================

@dataclass
class PyNNNetwork:
    """
    PyNN representation of an NIRGraph.

    `config` is retained so data conversion uses exactly the same
    conversion settings as graph conversion.

    `populations` contains every actual PyNN Population created for
    an NIR Input or CubaLIF node.

    `inputs` and `outputs` provide convenient subsets.

    Linear/Affine nodes are represented by `projections`.
    """

    config: ConversionConfig

    populations: dict[str, Any] = field(
        default_factory=dict
    )

    inputs: dict[str, Any] = field(
        default_factory=dict
    )

    outputs: dict[str, Any] = field(
        default_factory=dict
    )

    projections: dict[str, Any] = field(
        default_factory=dict
    )


# ============================================================================
# Utilities
# ============================================================================

def _array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()

    return np.asarray(value)


def _scalar(value):
    value = _array(value)

    if value.size == 1:
        return value.item()

    return value


def _time_to_pynn(
    value,
    config: ConversionConfig,
):
    return _scalar(
        _array(value)
    )


def _voltage_to_mv(value):
    return _scalar(
        _array(value)
    )


def _resistance_to_mohm(
    value,
    config: ConversionConfig,
):
    return _scalar(
        _array(value) * config.resistance_scale
    )


def _node_size(
    node,
    attribute: str,
) -> int:
    shape = _array(
        getattr(node, attribute)["input"]
    ).astype(int)

    if shape.size == 0:
        raise ValueError(
            f"{type(node).__name__}.{attribute} is empty."
        )

    return int(np.prod(shape))


def _is_weight_node(node) -> bool:
    return isinstance(
        node,
        (nir.Linear, nir.Affine),
    )


# ============================================================================
# CubaLIF
# ============================================================================

def _cubalif_parameters(
    node: nir.CubaLIF,
    config: ConversionConfig,
) -> dict[str, Any]:
    """
    Convert NIR CubaLIF parameters to standard PyNN parameters.

    Assumes:

        NIR time       = seconds
        NIR voltage    = volts
        NIR resistance = MOhm

    and:

        PyNN time       = milliseconds
        PyNN voltage    = millivolts
        PyNN capacitance = nF
    """

    tau_m = _array(
        _time_to_pynn(
            node.tau_mem,
            config,
        )
    )

    tau_syn = _array(
        _time_to_pynn(
            node.tau_syn,
            config,
        )
    )

    resistance = _array(
        _resistance_to_mohm(
            node.r,
            config,
        )
    )

    if np.any(resistance <= 0):
        raise ValueError(
            "CubaLIF resistance must be positive."
        )

    # tau_m [ms] = R [MOhm] * C [nF]
    capacitance = tau_m / resistance

    return {
        "tau_m": _scalar(tau_m),
        "tau_syn_E": _scalar(tau_syn),
        "tau_syn_I": _scalar(tau_syn),
        "cm": _scalar(capacitance),
        "v_rest": _voltage_to_mv(node.v_leak),
        "v_reset": _voltage_to_mv(node.v_reset),
        "v_thresh": _voltage_to_mv(node.v_threshold),
    }


def _make_cubalif_cell(
    node: nir.CubaLIF,
    config: ConversionConfig,
):
    try:
        cell_type = getattr(
            config.pynn,
            config.cell_type,
        )
    except AttributeError as exc:
        raise ValueError(
            f"PyNN backend does not provide "
            f"{config.cell_type!r}."
        ) from exc

    supported = {
        "IF_curr_exp",
        "IF_curr_alpha",
        "IF_cond_exp",
        "IF_cond_alpha",
    }

    if config.cell_type not in supported:
        raise ValueError(
            f"Unsupported CubaLIF cell type "
            f"{config.cell_type!r}. "
            f"Supported types: {sorted(supported)}"
        )

    #print(_cubalif_parameters(
    #        node,
    #        config,
    #    ))
    return cell_type(
        **_cubalif_parameters(
            node,
            config,
        )
    )


# ============================================================================
# Linear / Affine
# ============================================================================

def _validate_affine(
    name: str,
    node: nir.Affine,
):
    bias = getattr(
        node,
        "bias",
        None,
    )

    if bias is None:
        return

    bias = _array(bias)

    if np.any(bias != 0):
        raise ValueError(
            f"Affine node {name!r} has a non-zero bias. "
            "Only bias-free Linear/Affine nodes are supported."
        )


def _weight_matrix(
    name: str,
    node,
) -> np.ndarray:
    if isinstance(node, nir.Affine):
        _validate_affine(
            name,
            node,
        )

    if not _is_weight_node(node):
        raise TypeError(
            f"Node {name!r} is not Linear/Affine."
        )

    weight = _array(
        node.weight
    )

    if weight.ndim != 2:
        raise ValueError(
            f"{type(node).__name__} node {name!r} "
            f"must have a 2-D weight matrix, "
            f"got {weight.shape}."
        )

    return weight


# ============================================================================
# Graph topology
# ============================================================================

def _build_adjacency(
    graph: nir.NIRGraph,
):
    predecessors = {
        name: []
        for name in graph.nodes
    }

    successors = {
        name: []
        for name in graph.nodes
    }

    for edge in graph.edges:
        if len(edge) != 2:
            raise ValueError(
                f"Invalid NIR edge: {edge!r}"
            )

        source, target = edge

        if source not in graph.nodes:
            raise ValueError(
                f"Unknown source node {source!r}."
            )

        if target not in graph.nodes:
            raise ValueError(
                f"Unknown target node {target!r}."
            )

        successors[source].append(target)
        predecessors[target].append(source)

    return predecessors, successors


# ============================================================================
# PyNN projections
# ============================================================================

def _make_projection(
    config: ConversionConfig,
    pre,
    post,
    weights: np.ndarray,
    receptor_type: str,
    label: str,
):
    """
    Construct a zero-delay StaticSynapse projection.

    NIR matrix convention:

        weights[post, pre]
    """

    post_indices, pre_indices = np.nonzero(
        weights
    )

    if len(post_indices) == 0:
        return None

    connections = [
        (
            int(pre_index),
            int(post_index),
            float(
                weights[
                    post_index,
                    pre_index,
                ]
            ),
        )
        for post_index, pre_index in zip(
            post_indices,
            pre_indices,
        )
    ]

    connector = config.pynn.FromListConnector(
        connections,
        column_names=("weight",),
    )

    return config.pynn.Projection(
        pre,
        post,
        connector,
        synapse_type=config.pynn.StaticSynapse(),
        receptor_type=receptor_type,
        label=label,
    )


def _convert_weight_node(
    name: str,
    node,
    pre,
    post,
    config: ConversionConfig,
):
    weight = _weight_matrix(
        name,
        node,
    )

    expected_shape = (
        len(post),
        len(pre),
    )

    if weight.shape != expected_shape:
        raise ValueError(
            f"{type(node).__name__} node {name!r} has "
            f"weight shape {weight.shape}, but connected "
            f"populations require {expected_shape}."
        )

    positive = np.maximum(
        weight,
        0.0,
    )

    negative = np.maximum(
        -weight,
        0.0,
    )

    projections = {}

    projection = _make_projection(
        config=config,
        pre=pre,
        post=post,
        weights=positive,
        receptor_type="excitatory",
        label=f"{name}:exc",
    )
    #print(projection.get("weight", format="array"))

    if projection is not None:
        projections["exc"] = projection

    projection = _make_projection(
        config=config,
        pre=pre,
        post=post,
        weights=-negative,
        receptor_type="inhibitory",
        label=f"{name}:inh",
    )
    #print(projection.get("weight", format="array"))

    if projection is not None:
        projections["inh"] = projection

    return projections


# ============================================================================
# NIRGraph -> PyNN
# ============================================================================

def from_nir(
    graph: nir.NIRGraph,
    config: ConversionConfig,
) -> PyNNNetwork:
    """
    Convert an NIRGraph into a PyNNNetwork.

    Supported NIR nodes:

        Input
        CubaLIF
        Linear
        Affine
        Output

    Linear/Affine constraints:

        * exactly one incoming edge
        * exactly one outgoing edge
        * no non-zero bias

    Recurrent connections are supported because the pre- and post-
    populations may be identical.
    """

    if not isinstance(
        graph,
        nir.NIRGraph,
    ):
        raise TypeError(
            f"Expected nir.NIRGraph, got {type(graph)!r}."
        )

    network = PyNNNetwork(
        config=config
    )

    predecessors, successors = _build_adjacency(
        graph
    )

    # ------------------------------------------------------------------
    # Create all actual PyNN populations.
    # ------------------------------------------------------------------

    for name, node in graph.nodes.items():

        if isinstance(node, nir.Input):

            size = _node_size(
                node,
                "input_type",
            )

            population = config.pynn.Population(
                size,
                config.pynn.SpikeSourceArray(),
                label=(
                    f"{config.population_prefix}{name}"
                ),
            )

            network.populations[name] = population
            network.inputs[name] = population

        elif isinstance(node, nir.CubaLIF):

            size = len(
                _array(
                    node.v_leak
                ).reshape(-1)
            )

            population = config.pynn.Population(
                size,
                _make_cubalif_cell(
                    node,
                    config,
                ),
                label=(
                    f"{config.population_prefix}{name}"
                ),
                initial_values={"v": 0.}
            )
            population.record("v")

            network.populations[name] = population

        elif _is_weight_node(node):
            continue

        elif isinstance(node, nir.Output):
            continue

        else:
            raise NotImplementedError(
                f"Unsupported NIR node type "
                f"{type(node).__name__!r} "
                f"for node {name!r}."
            )

    # ------------------------------------------------------------------
    # Convert Linear/Affine nodes into projections.
    # ------------------------------------------------------------------

    for name, node in graph.nodes.items():

        if not _is_weight_node(node):
            continue

        incoming = predecessors[name]
        outgoing = successors[name]

        if len(incoming) != 1:
            raise ValueError(
                f"{type(node).__name__} node {name!r} has "
                f"{len(incoming)} incoming edges; "
                "exactly one is required."
            )

        if len(outgoing) != 1:
            raise ValueError(
                f"{type(node).__name__} node {name!r} has "
                f"{len(outgoing)} outgoing edges; "
                "exactly one is required."
            )

        pre_name = incoming[0]
        post_name = outgoing[0]

        if pre_name not in network.populations:
            raise ValueError(
                f"{name!r}: predecessor {pre_name!r} "
                "does not resolve to a population."
            )

        if post_name not in network.populations:
            raise ValueError(
                f"{name!r}: successor {post_name!r} "
                "does not resolve to a population."
            )

        projections = _convert_weight_node(
            name=name,
            node=node,
            pre=network.populations[pre_name],
            post=network.populations[post_name],
            config=config,
        )

        for kind, projection in projections.items():
            network.projections[
                f"{name}:{kind}"
            ] = projection

    # ------------------------------------------------------------------
    # Resolve Output nodes.
    # ------------------------------------------------------------------

    for name, node in graph.nodes.items():

        if not isinstance(
            node,
            nir.Output,
        ):
            continue

        incoming = predecessors[name]

        if len(incoming) != 1:
            raise ValueError(
                f"Output node {name!r} has "
                f"{len(incoming)} incoming edges; "
                "exactly one is required."
            )

        source = incoming[0]

        if source not in network.populations:
            raise ValueError(
                f"Output node {name!r}: source {source!r} "
                "does not resolve to a population."
            )

        network.outputs[name] = (
            network.populations[source]
        )

    # ------------------------------------------------------------------
    # Automatically record spikes from every actual population.
    #
    # This includes:
    #
    #   * Input / SpikeSourceArray populations
    #   * CubaLIF populations
    #
    # Linear/Affine nodes have no population and therefore nothing
    # to record.
    # ------------------------------------------------------------------

    for population in network.populations.values():
        population.record("spikes")

    return network


# ============================================================================
# NIRData -> PyNN
# ============================================================================

def _event_to_spike_times(
    event,
    population_size: int,
    config: ConversionConfig,
):
    """
    Convert an NIR event representation into PyNN spike-time lists.

    Returns:

        [
            [times for neuron 0],
            [times for neuron 1],
            ...
        ]
    """

    idx = _array(
        event.idx
    ).reshape(-1)

    time = _array(
        event.time
    ).reshape(-1)

    if idx.shape != time.shape:
        raise ValueError(
            "EventData.idx and EventData.time must have "
            "the same shape."
        )

    if np.any(
        idx >= population_size
    ):
        raise ValueError(
            "NIR event contains a neuron index outside "
            f"[0, {population_size})."
        )

    result = [
        []
        for _ in range(population_size)
    ]

    for neuron, timestamp in zip(
        idx,
        time,
    ):
        if timestamp <= 0.0001:
            continue
        if neuron != -1:
            #print(timestamp)
            result[int(neuron)].append(
                float(timestamp)
                * config.time_scale
            )

    return result


def _time_gridded_to_spike_times(
    data,
    population_size: int,
    config: ConversionConfig,
):
    """
    Convert a time-gridded NIR observable into PyNN spike times.

    The NIRData accessor is responsible for normalizing the underlying
    representation. The adapter therefore only consumes the returned
    time-gridded data.
    """

    values = _array(
        data.data
    )

    if values.ndim != 3:
        raise ValueError(
            "Expected a single-batch time-gridded observable "
            "with three dimensions."
        )

    # Expected normalized ordering:
    #
    #     time, batch, neuron
    #
    n_time, batch_size, n_neuron = values.shape

    if batch_size != 1:
        raise ValueError(
            "from_nir_data() only supports one batch entry; "
            f"got {batch_size}."
        )

    if n_neuron != population_size:
        raise ValueError(
            f"Time-gridded neuron dimension is {n_neuron}, "
            f"but population size is {population_size}."
        )

    dt = float(
        _array(
            data.dt
        ).reshape(-1)[0]
    )

    if dt <= 0:
        raise ValueError(
            f"Time-gridded dt must be positive, got {dt}."
        )

    result = [
        []
        for _ in range(population_size)
    ]

    sample = values[:, 0, :]

    time_indices, neuron_indices = np.nonzero(
        sample
    )

    for time_index, neuron_index in zip(
        time_indices,
        neuron_indices,
    ):
        if sample[
            time_index,
            neuron_index
        ] != 0:
            result[int(neuron_index)].append(
                float(time_index)
                * dt
                * config.time_scale
            )

    return result


def _node_data_to_spike_times(
    node_data,
    population_size: int,
    config: ConversionConfig,
):
    """
    Use the proposed NIRData interface rather than inspecting the
    concrete observable representation.

    Prefer events because they map directly to SpikeSourceArray.
    """

    event = node_data["spikes"].get_event(10000)

    return _event_to_spike_times(
        event,
        population_size,
        config,
    )

    #try:
    #    data = node_data.get_time_gridded()
    #except (
    #    TypeError,
    #    ValueError,
    #    NotImplementedError,
    #) as exc:
    #    raise ValueError(
    #        "Input node data cannot be represented as either "
    #        "event or time-gridded data."
    #    ) from exc

    #return _time_gridded_to_spike_times(
    #    data,
    #    population_size,
    #    config,
    #)


def from_nir_data(
    nir_data,
    network: PyNNNetwork,
) -> PyNNNetwork:
    """
    Populate all NIR Input populations from NIRData.

    The input data must contain exactly one batch entry.

    The conversion configuration is taken from `network.config`.
    """

    if not isinstance(
        network,
        PyNNNetwork,
    ):
        raise TypeError(
            f"network must be a PyNNNetwork, "
            f"got {type(network)!r}."
        )

    for name, population in network.inputs.items():

        # The proposed NIRData interface exposes node data by name.
        try:
            node_data = nir_data[name]
        except (
            KeyError,
            TypeError,
            IndexError,
        ):
            try:
                node_data = nir_data.nodes[name]
            except (
                KeyError,
                TypeError,
                AttributeError,
            ) as exc:
                raise ValueError(
                    f"NIRData contains no data for "
                    f"input node {name!r}."
                ) from exc

        spike_times = _node_data_to_spike_times(
            node_data,
            len(population),
            network.config,
        )

        #print(spike_times)
        population.set(
            spike_times=spike_times
        )

    return network


# ============================================================================
# PyNN -> NIRData
# ============================================================================

def _recorded_spikes(
    population,
):
    """
    Extract recorded spikes from a PyNN population.

    Returns:

        indices, times_ms
    """

    data = population.get_data(
        variables=["spikes"]
    )

    if not data.segments:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    segment = data.segments[-1]

    indices = []
    times = []

    for neuron_index, spike_train in enumerate(
        segment.spiketrains
    ):
        try:
            values = (
                spike_train
                .rescale("ms")
                .magnitude
            )
        except AttributeError:
            values = np.asarray(
                spike_train,
                dtype=float,
            )

        values = np.asarray(
            values,
            dtype=float,
        ).reshape(-1)

        indices.extend(
            [neuron_index] * len(values)
        )

        times.extend(
            values.tolist()
        )

    return (
        np.asarray(
            indices,
            dtype=np.int64,
        ),
        np.asarray(
            times,
            dtype=np.float64,
        ),
    )


def _population_to_event_data(
    population,
    config: ConversionConfig,
):
    """
    Convert PyNN recorded spikes into NIR event data.

    PyNN -> NIR:

        ms -> seconds
    """

    indices, times_ms = _recorded_spikes(
        population
    )

    times_s = (
        times_ms / config.time_scale
    )

    return nir.EventData(
        idx=indices,
        time=times_s,
        n_neurons = len(population),
        t_max = config.pynn.get_current_time() / config.time_scale
    )


def to_nir_data(
    network: PyNNNetwork,
):
    """
    Convert recorded spikes from every population to NIRData.

    Every actual population created by from_nir() is included:

        Input
        CubaLIF

    Linear/Affine nodes do not produce observables and therefore are
    not included.

    Returns a single NIRData object keyed by the original NIR node
    names.
    """

    if not isinstance(
        network,
        PyNNNetwork,
    ):
        raise TypeError(
            f"network must be a PyNNNetwork, "
            f"got {type(network)!r}."
        )

    nodes = {}

    for name, population in network.populations.items():

        spikes = _population_to_event_data(
            population,
            network.config,
        )

        nodes[name] = nir.NIRNodeData(
            observables={
                "spikes": spikes,
            }
        )

    return nir.NIRGraphData(
        nodes=nodes
    )


# ============================================================================
# Batched NIRData -> PyNN -> NIRData
# ============================================================================

def _get_runtime(
    network: PyNNNetwork,
) -> float:
    """
    Current PyNN simulation time in NIR seconds.
    """

    return float(
        network.config.pynn.get_current_time()
        / network.config.time_scale
    )


def apply(
    input_data,
    network: PyNNNetwork,
    runtime: float,
):
    """
    Execute one NIRData batch entry.

    Parameters
    ----------
    input_data:
        Single-batch NIRData.

    network:
        Converted PyNN network.

    runtime:
        Simulation duration in NIR seconds.
    """

    # Set the SpikeSourceArray inputs.
    from_nir_data(
        input_data,
        network,
    )

    # PyNN uses milliseconds.
    network.config.pynn.run(
        runtime * network.config.time_scale
    )

    return to_nir_data(
        network
    )


import nir
import torch
import nirtorch

nir_graph = nir.read("test1.nir")
print(nir_graph)

#nir_graph = nir.NIRGraph(
#    nodes = {
#        "input" : nir.Input(input_type=np.array([1])),
#        "linear_ih" : nir.Linear(weight=-2 * np.ones((1,1)).T),
#        "hidden_lif" : nir.CubaLIF(
#            tau_mem=np.array([10.]),
#            tau_syn=np.array([5.]),
#            r=np.array([1]),
#            v_leak=np.array([0]),
#            v_reset=np.array([0]),
#            v_threshold=np.array([1])
#        ),
#        "output" : nir.Output(output_type=np.array([1]))
#    },
#    edges = [
#        ("input", "linear_ih"),
#        ("linear_ih", "hidden_lif"),
#        ("hidden_lif", "output")
#    ]
#)



ds_test = torch.load("../braille_dataset/ds_test.pt")

#from pyNN import nest
from pyNN import neuron
config = ConversionConfig(
    pynn=nest,
)

#nir_data = NIRGraphData(
#    nodes={"input": NIRNodeData({"spikes": EventData(idx=np.array([[0, 0, 0, 0, 0]]), time=np.array([[1e-4, 1e-3, 2e-3, 3e-3, 4e-3]]), n_neurons=1, t_max=20.)})})
#
#nest.setup(timestep=0.01, min_delay=0.01)
#
#network = from_nir(
#    nir_graph,
#    config,
#)
#
#outputs = apply(nir_data, network, 20e-3)
#print(outputs)
#
#from matplotlib import pyplot as plt
#
#samples = network.populations["hidden_lif"].get_data("v").segments[0].filter(name="v")[0]
#plt.plot(samples.times, samples)
#plt.savefig("test.pdf")
#exit()

#print(nir_graph)

correct = []
for i in range(len(ds_test)):
    #print(ds_test[i][0])
    #print(ds_test[i][0].shape)
    nir_data = nirtorch.to_nir_data({"input": ds_test[i][0].unsqueeze(0)}, dt=1e-4, dimension_order=("batch", "time", "neuron"))
    runtime = nir_data.nodes["input"].observables["spikes"].shape[1] * 1e-4
    #print(runtime)
    test_labels = np.asarray(ds_test[i][1])

    nest.setup(timestep=0.001, min_delay=0.001)

    network = from_nir(
        nir_graph,
        config,
    )

    #print(network.populations)
    #print(network.projections)

    outputs = apply(nir_data, network, runtime)
    #print(outputs)
    counts = [0 for j in range(7)]
    for neuron in outputs.nodes["lif2"].observables["spikes"].idx:
        counts[neuron] += 1
    #print(counts)
    print(np.argmax(counts), test_labels)
    classification = np.argmax(counts)
    correct.append(classification == test_labels)
    #print(sum(correct) / (i + 1))

    from matplotlib import pyplot as plt

    samples = network.populations["lif1.lif"].get_data("v").segments[0].filter(name="v")[0]
    plt.plot(samples.times, samples)
    plt.savefig(f"test_{i}.pdf")
    plt.clf()



    nest.end()
print(sum(correct) / len(ds_test))
