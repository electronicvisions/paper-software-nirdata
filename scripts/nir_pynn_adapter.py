from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import nir


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ConversionConfig:
    """
    Configuration for NIR -> PyNN conversion.

    Parameters
    ----------
    pynn:
        Imported PyNN backend, e.g.

            from pyNN import nest
            config = ConversionConfig(pynn=nest)

    cell_type:
        Standard PyNN cell type used for NIR CubaLIF nodes.

        The default, IF_curr_exp, is the closest standard PyNN
        representation of CubaLIF.

    time_scale:
        Conversion factor from NIR seconds to PyNN milliseconds.

    resistance_scale:
        Conversion factor for the NIR resistance parameter to MOhm.

        The default assumes that the numerical NIR resistance value
        is already expressed in MOhm.

    population_prefix:
        Optional prefix for generated PyNN population labels.
    """

    pynn: Any

    cell_type: str = "IF_curr_exp"

    time_scale: float = 1000.0

    resistance_scale: float = 1.0

    population_prefix: str = ""


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class PyNNNetwork:
    """
    Result of NIR -> PyNN conversion.

    inputs:
        NIR Input name -> PyNN SpikeSourceArray Population

    populations:
        NIR CubaLIF name -> PyNN neuron Population

    projections:
        '<NIR synapse name>:exc' -> excitatory PyNN Projection
        '<NIR synapse name>:inh' -> inhibitory PyNN Projection

    outputs:
        NIR Output name -> PyNN Population producing that output

    node_to_pynn:
        Mapping from NIR node names to their PyNN representation.

        Input and CubaLIF nodes map to PyNN Populations.
        Linear/Affine nodes map to their corresponding source population
        for convenience.
    """

    inputs: dict[str, Any] = field(default_factory=dict)

    populations: dict[str, Any] = field(default_factory=dict)

    projections: dict[str, Any] = field(default_factory=dict)

    outputs: dict[str, Any] = field(default_factory=dict)

    node_to_pynn: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------

def _array(value) -> np.ndarray:
    """
    Convert numpy / torch-like values to numpy arrays.
    """
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()

    return np.asarray(value)


def _scalar(value):
    """
    Return a Python scalar for a one-element array, otherwise the array.
    """
    value = _array(value)

    if value.size == 1:
        return value.item()

    return value


def _time_to_ms(value, config: ConversionConfig):
    """
    Convert NIR seconds -> PyNN milliseconds.
    """
    return _scalar(
        _array(value) * config.time_scale
    )


def _voltage_to_mv(value):
    """
    Convert NIR volts -> PyNN millivolts.
    """
    return _scalar(
        _array(value) * 1000.0
    )


def _resistance_to_mohm(
    value,
    config: ConversionConfig,
):
    """
    Convert NIR resistance -> MOhm.

    By default this is a no-op numerically because the adapter assumes
    NIR's resistance parameter is expressed in MOhm.
    """
    return _scalar(
        _array(value) * config.resistance_scale
    )


def _node_size(node, attribute: str) -> int:
    """
    Extract a flattened population size from an NIR shape attribute.
    """
    value = _array(
        getattr(node, attribute)["input"]
    ).astype(int)

    if value.size == 0:
        raise ValueError(
            f"{type(node).__name__}.{attribute} has an empty shape."
        )

    return int(np.prod(value))


# ---------------------------------------------------------------------------
# NIR node classification
# ---------------------------------------------------------------------------

def _is_weight_node(node) -> bool:
    """
    Return True for NIR nodes represented as PyNN projections.
    """
    return isinstance(
        node,
        (nir.Linear, nir.Affine),
    )


# ---------------------------------------------------------------------------
# CubaLIF -> PyNN conversion
# ---------------------------------------------------------------------------

def _cubalif_parameters(
    node: nir.CubaLIF,
    config: ConversionConfig,
) -> dict[str, Any]:
    """
    Convert NIR CubaLIF parameters to a standard PyNN LIF model.

    NIR:
        tau_mem       seconds
        tau_syn       seconds
        r             MOhm
        v_leak        volts
        v_reset       volts
        v_threshold   volts

    PyNN IF_curr_exp:
        tau_m         ms
        tau_syn_E     ms
        tau_syn_I     ms
        cm            nF
        v_rest        mV
        v_reset       mV
        v_thresh      mV

    The membrane capacitance is derived from:

        tau_m = R * C

    with:

        tau_m : ms
        R     : MOhm
        C     : nF
    """

    tau_m = _array(
        _time_to_ms(
            node.tau_mem,
            config,
        )
    )

    tau_syn = _array(
        _time_to_ms(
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

    # ms = MOhm * nF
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
    """
    Construct the configured standard PyNN cell type for a CubaLIF node.
    """

    try:
        cell_type = getattr(
            config.pynn,
            config.cell_type,
        )
    except AttributeError as exc:
        raise ValueError(
            f"PyNN backend {config.pynn!r} does not provide "
            f"standard cell type {config.cell_type!r}."
        ) from exc

    supported = {
        "IF_curr_exp",
        "IF_curr_alpha",
        "IF_cond_exp",
        "IF_cond_alpha",
    }

    if config.cell_type not in supported:
        raise ValueError(
            f"Unsupported CubaLIF target cell type "
            f"{config.cell_type!r}. "
            f"Expected one of {sorted(supported)}."
        )

    parameters = _cubalif_parameters(
        node,
        config,
    )

    return cell_type(
        **parameters
    )


# ---------------------------------------------------------------------------
# Linear / Affine handling
# ---------------------------------------------------------------------------

def _validate_affine(
    name: str,
    node: nir.Affine,
):
    """
    Validate the no-bias restriction.

    Affine is allowed only when it has no bias or a zero bias.
    """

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
            "This NIR -> PyNN adapter does not support biases."
        )


def _weight_matrix(
    name: str,
    node,
) -> np.ndarray:
    """
    Extract and validate a Linear/Affine weight matrix.

    NIR convention:

        W[post_neuron, pre_neuron]
    """

    if isinstance(node, nir.Affine):
        _validate_affine(
            name,
            node,
        )

    if not isinstance(
        node,
        (nir.Linear, nir.Affine),
    ):
        raise TypeError(
            f"Node {name!r} is not a Linear or Affine node."
        )

    weight = _array(
        node.weight
    )

    if weight.ndim != 2:
        raise ValueError(
            f"{type(node).__name__} node {name!r} must have a "
            f"2-D weight matrix, got shape {weight.shape}."
        )

    return weight


# ---------------------------------------------------------------------------
# PyNN Projection construction
# ---------------------------------------------------------------------------

def _make_projection(
    config: ConversionConfig,
    pre,
    post,
    weights: np.ndarray,
    receptor_type: str,
    label: str,
):
    """
    Construct one PyNN StaticSynapse projection.

    The NIR matrix is:

        W[post, pre]

    whereas FromListConnector expects:

        (pre, post, weight)

    Delay is always exactly zero as required by the conversion.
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
        for post_index, pre_index
        in zip(
            post_indices,
            pre_indices,
        )
    ]

    connector = config.pynn.FromListConnector(
        connections,
        column_names=("weight",),
    )

    synapse = config.pynn.StaticSynapse()

    return config.pynn.Projection(
        pre,
        post,
        connector,
        synapse_type=synapse,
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
    """
    Convert one NIR Linear/Affine node into:

        positive weights -> excitatory Projection
        negative weights -> inhibitory Projection

    Both projections use StaticSynapse(delay=0).
    """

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
            f"{type(node).__name__} node {name!r} has weight "
            f"shape {weight.shape}, but the connected PyNN "
            f"populations require shape {expected_shape} "
            f"(post={len(post)}, pre={len(pre)})."
        )

    # Positive NIR weights are excitatory.
    excitatory_weights = np.maximum(
        weight,
        0.0,
    )

    # Negative NIR weights become positive magnitudes on the
    # inhibitory PyNN receptor.
    inhibitory_weights = np.maximum(
        -weight,
        0.0,
    )

    projections = {}

    excitatory = _make_projection(
        config=config,
        pre=pre,
        post=post,
        weights=excitatory_weights,
        receptor_type="excitatory",
        label=f"{name}:exc",
    )

    if excitatory is not None:
        projections["excitatory"] = excitatory

    inhibitory = _make_projection(
        config=config,
        pre=pre,
        post=post,
        weights=inhibitory_weights,
        receptor_type="inhibitory",
        label=f"{name}:inh",
    )

    if inhibitory is not None:
        projections["inhibitory"] = inhibitory

    return projections


# ---------------------------------------------------------------------------
# Graph topology
# ---------------------------------------------------------------------------

def _build_adjacency(
    graph: nir.NIRGraph,
):
    """
    Construct predecessor/successor lists from the NIR graph.
    """

    nodes = graph.nodes

    predecessors = {
        name: []
        for name in nodes
    }

    successors = {
        name: []
        for name in nodes
    }

    for edge in graph.edges:
        if len(edge) != 2:
            raise ValueError(
                f"Invalid NIR edge: {edge!r}"
            )

        source, target = edge

        if source not in nodes:
            raise ValueError(
                f"NIR edge references unknown source "
                f"node {source!r}."
            )

        if target not in nodes:
            raise ValueError(
                f"NIR edge references unknown target "
                f"node {target!r}."
            )

        successors[source].append(
            target
        )

        predecessors[target].append(
            source
        )

    return predecessors, successors


# ---------------------------------------------------------------------------
# Main adapter
# ---------------------------------------------------------------------------

def from_nir(
    graph: nir.NIRGraph,
    config: ConversionConfig,
) -> PyNNNetwork:
    """
    Convert an NIRGraph to a PyNN network.

    Supported NIR nodes:

        Input
        CubaLIF
        Linear
        Affine
        Output

    Structural assumptions:

    * Linear/Affine has exactly one incoming edge.
    * Linear/Affine has exactly one outgoing edge.
    * Affine has no non-zero bias.
    * Synaptic delay is always zero.
    * Linear/Affine weights may be signed.
    * Signed weights are split into separate excitatory and
      inhibitory projections.
    * Recurrence is allowed between neuron populations.

    For example, this is supported:

        Input -> Linear -> LIF -> Linear -> LIF -> Output
                            ^               |
                            |               |
                            +---- Linear <-+

    provided every Linear/Affine node itself has exactly one
    predecessor and one successor.
    """

    if not isinstance(
        graph,
        nir.NIRGraph,
    ):
        raise TypeError(
            f"Expected nir.NIRGraph, got {type(graph)!r}."
        )

    result = PyNNNetwork()

    predecessors, successors = _build_adjacency(
        graph
    )

    # ------------------------------------------------------------------
    # Pass 1:
    #
    # Create all populations.
    #
    # Linear/Affine nodes do not create populations.
    # ------------------------------------------------------------------

    for name, node in graph.nodes.items():

        # --------------------------------------------------------------
        # Input
        # --------------------------------------------------------------

        if isinstance(
            node,
            nir.Input,
        ):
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

            result.inputs[name] = population
            result.node_to_pynn[name] = population

        # --------------------------------------------------------------
        # CubaLIF
        # --------------------------------------------------------------

        elif isinstance(
            node,
            nir.CubaLIF,
        ):
            v_leak = _array(
                node.v_leak
            ).reshape(-1)

            size = len(v_leak)

            cell = _make_cubalif_cell(
                node,
                config,
            )

            population = config.pynn.Population(
                size,
                cell,
                label=(
                    f"{config.population_prefix}{name}"
                ),
            )

            result.populations[name] = population
            result.node_to_pynn[name] = population

        # --------------------------------------------------------------
        # Linear/Affine
        # --------------------------------------------------------------

        elif _is_weight_node(node):
            # Converted into projections in pass 2.
            continue

        # --------------------------------------------------------------
        # Output
        # --------------------------------------------------------------

        elif isinstance(
            node,
            nir.Output,
        ):
            # Resolved after all populations have been created.
            continue

        else:
            raise NotImplementedError(
                f"Unsupported NIR node type "
                f"{type(node).__name__!r} "
                f"for node {name!r}."
            )

    # ------------------------------------------------------------------
    # Pass 2:
    #
    # Convert Linear/Affine nodes into projections.
    # ------------------------------------------------------------------

    for name, node in graph.nodes.items():

        if not _is_weight_node(node):
            continue

        incoming = predecessors[name]
        outgoing = successors[name]

        # Your topology constraint.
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

        if pre_name not in result.node_to_pynn:
            raise ValueError(
                f"{type(node).__name__} node {name!r}: "
                f"predecessor {pre_name!r} does not resolve "
                "to a PyNN population."
            )

        if post_name not in result.node_to_pynn:
            raise ValueError(
                f"{type(node).__name__} node {name!r}: "
                f"successor {post_name!r} does not resolve "
                "to a PyNN population."
            )

        pre = result.node_to_pynn[
            pre_name
        ]

        post = result.node_to_pynn[
            post_name
        ]

        projections = _convert_weight_node(
            name=name,
            node=node,
            pre=pre,
            post=post,
            config=config,
        )

        # Store projections using:
        #
        #     <node>:exc
        #     <node>:inh

        for kind, projection in projections.items():
            result.projections[
                f"{name}:{kind}"
            ] = projection

    # ------------------------------------------------------------------
    # Pass 3:
    #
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

        source_name = incoming[0]

        if source_name not in result.node_to_pynn:
            raise ValueError(
                f"Output node {name!r}: source "
                f"{source_name!r} does not resolve to "
                "a PyNN population."
            )

        result.outputs[name] = result.node_to_pynn[
            source_name
        ]

    return result



from collections.abc import Mapping

#from nir import (
#    NIRGraphData,
#    NIRNodeData,
#    EventData,
#    TimeGriddedData,
#)
#
## ---------------------------------------------------------------------------
## NIRData -> PyNN input data
## ---------------------------------------------------------------------------
#
#def _get_spike_observable(node_data: NIRNodeData):
#    """
#    Extract the 'spikes' observable from an NIRNodeData object.
#    """
#    observables = node_data.observables
#
#    if "spikes" not in observables:
#        raise ValueError(
#            "Input NIRNodeData does not contain a 'spikes' observable."
#        )
#
#    return observables["spikes"]
#
#
#def _event_data_to_spike_times(
#    data: EventData,
#    population_size: int,
#    config: ConversionConfig,
#) -> list[list[float]]:
#    """
#    Convert single-sample EventData into PyNN SpikeSourceArray format.
#
#    NIR EventData stores:
#
#        idx  - neuron indices
#        time - spike times in seconds
#
#    PyNN SpikeSourceArray expects:
#
#        [
#            [times for neuron 0],
#            [times for neuron 1],
#            ...
#        ]
#
#    with times in milliseconds.
#    """
#
#    idx = _array(data.idx).reshape(-1)
#    time = _array(data.time).reshape(-1)
#
#    if idx.shape != time.shape:
#        raise ValueError(
#            "EventData.idx and EventData.time must have the same shape."
#        )
#
#    if np.any(idx < 0) or np.any(idx >= population_size):
#        raise ValueError(
#            "EventData contains a neuron index outside the input "
#            f"population range [0, {population_size})."
#        )
#
#    spike_times = [
#        []
#        for _ in range(population_size)
#    ]
#
#    time_ms = time * config.time_scale
#
#    for neuron_index, spike_time in zip(idx, time_ms):
#        spike_times[int(neuron_index)].append(
#            float(spike_time)
#        )
#
#    return spike_times
#
#
#def _time_gridded_to_spike_times(
#    data: TimeGriddedData,
#    population_size: int,
#    config: ConversionConfig,
#) -> list[list[float]]:
#    """
#    Convert single-sample binary TimeGriddedData into PyNN
#    SpikeSourceArray format.
#
#    NIR TimeGriddedData has shape:
#
#        (n_samples, n_time_steps, n_neurons)
#
#    The caller guarantees that n_samples == 1.
#
#    A spike at time step k is assigned time:
#
#        k * dt
#
#    where dt is in seconds.
#    """
#
#    values = _array(data.data)
#
#    if values.ndim != 3:
#        raise ValueError(
#            "TimeGriddedData.data must have shape "
#            "(n_samples, n_time_steps, n_neurons), "
#            f"got {values.shape}."
#        )
#
#    if values.shape[0] != 1:
#        raise ValueError(
#            "from_nir_data() only supports a single batch entry; "
#            f"got {values.shape[0]} samples."
#        )
#
#    _, n_time_steps, n_neurons = values.shape
#
#    if n_neurons != population_size:
#        raise ValueError(
#            "TimeGriddedData neuron dimension does not match the "
#            f"input population: data has {n_neurons}, "
#            f"population has {population_size}."
#        )
#
#    dt = float(
#        _array(data.dt).reshape(-1)[0]
#    )
#
#    if dt <= 0:
#        raise ValueError(
#            f"TimeGriddedData.dt must be positive, got {dt}."
#        )
#
#    spike_times = [
#        []
#        for _ in range(population_size)
#    ]
#
#    # The single batch entry.
#    sample = values[0]
#
#    # Find all non-zero entries.
#    time_indices, neuron_indices = np.nonzero(
#        sample
#    )
#
#    for time_index, neuron_index in zip(
#        time_indices,
#        neuron_indices,
#    ):
#        # Binary spike data should contain 0/1 values.
#        # Treat any non-zero value as a spike.
#        if sample[time_index, neuron_index] != 0:
#            spike_time_ms = (
#                float(time_index) * dt * config.time_scale
#            )
#
#            spike_times[int(neuron_index)].append(
#                spike_time_ms
#            )
#
#    return spike_times
#
#
#def _nir_node_data_to_spike_times(
#    node_data: NIRNodeData,
#    population_size: int,
#    config: ConversionConfig,
#):
#    """
#    Convert the spikes observable of an NIR input node to
#    SpikeSourceArray spike-time lists.
#    """
#
#    data = _get_spike_observable(
#        node_data
#    )
#
#    if isinstance(data, EventData):
#        return _event_data_to_spike_times(
#            data,
#            population_size,
#            config,
#        )
#
#    if isinstance(data, TimeGriddedData):
#        return _time_gridded_to_spike_times(
#            data,
#            population_size,
#            config,
#        )
#
#    raise TypeError(
#        "Unsupported spike data type for PyNN input conversion: "
#        f"{type(data).__name__}. Expected EventData or "
#        "TimeGriddedData."
#    )
#
#
#def from_nir_data(
#    nir_data: NIRGraphData,
#    network: PyNNNetwork,
#    config: ConversionConfig,
#):
#    """
#    Set PyNN input SpikeSourceArray populations from NIRGraphData.
#
#    Only a single batch entry is supported.
#
#    For every NIR Input node, the method looks up the corresponding
#    'spikes' observable in NIRGraphData and sets the spike times of
#    the corresponding PyNN SpikeSourceArray population.
#
#    Spike times are converted from seconds (NIR) to milliseconds
#    (PyNN).
#
#    Parameters
#    ----------
#    nir_data:
#        NIRGraphData containing the input spike data.
#
#    network:
#        Result returned by from_nir().
#
#    config:
#        Same ConversionConfig used for from_nir().
#
#    Returns
#    -------
#    PyNNNetwork
#        The same network object, after its input spike sources have
#        been populated.
#    """
#
#    if not isinstance(
#        nir_data,
#        NIRGraphData,
#    ):
#        raise TypeError(
#            f"nir_data must be an NIRGraphData, "
#            f"got {type(nir_data)!r}."
#        )
#
#    if not isinstance(
#        network,
#        PyNNNetwork,
#    ):
#        raise TypeError(
#            f"network must be a PyNNNetwork, "
#            f"got {type(network)!r}."
#        )
#
#    # NIRGraphData represents one batch of graph data, but its individual
#    # observables can themselves have a batch dimension depending on their
#    # representation. EventData is inherently one event stream, whereas
#    # TimeGriddedData explicitly exposes n_samples.
#    #
#    # Validate TimeGriddedData in its conversion helper.
#
#    for name, population in network.inputs.items():
#
#        if name not in nir_data.nodes:
#            raise ValueError(
#                f"NIRGraphData contains no data for input node "
#                f"{name!r}."
#            )
#
#        node_data = nir_data.nodes[name]
#
#        spike_times = _nir_node_data_to_spike_times(
#            node_data=node_data,
#            population_size=len(population),
#            config=config,
#        )
#
#        population.set(
#            spike_times=spike_times
#        )
#
#    return network




import nir
from pyNN import nest

config = ConversionConfig(
    pynn=nest,
)

nest.setup(timestep=0.1, min_delay=0.1)

nir_graph = nir.NIRGraph(
    nodes = {
        "input" : nir.Input(input_type=np.array([12])),
        "linear_ih" : nir.Linear(weight=np.ones((12,40)).T),
        "hidden_lif" : nir.CubaLIF(
            tau_mem=np.array(40*[1]),
            tau_syn=np.array(40*[1]),
            r=np.array(40*[1]),
            v_leak=np.array(40*[0]),
            v_reset=np.array(40*[0]),
            v_threshold=np.array(40*[1])
        ),
        "linear_hh" : nir.Linear(weight=np.ones((40,40))),
        "linear_ho" : nir.Linear(weight=np.ones((40,7)).T),
        "output_lif" : nir.CubaLIF(
            tau_mem=np.array(7*[1]),
            tau_syn=np.array(7*[1]),
            r=np.array(7*[1]),
            v_leak=np.array(7*[0]),
            v_reset=np.array(7*[0]),
            v_threshold=np.array(7*[1])
        ),
        "output" : nir.Output(output_type=np.array([7]))
    },
    edges = [
        ("input", "linear_ih"),
        ("linear_ih", "hidden_lif"),
        ("hidden_lif", "linear_hh"),
        ("linear_hh", "hidden_lif"),
        ("hidden_lif", "linear_ho"),
        ("linear_ho", "output_lif"),
        ("output_lif", "output")
    ]
)

network = from_nir(
    nir_graph,
    config,
)


#nid_data = NIRData(
#    nodes={"input": NIRNodeData(spikes=EventData(idx=[[0, 1, 3, 5]], time=[[0.1, 0.2, 0.3, 0.4]]))})
#
#from_nir_data(
#    nir_data,
#    network,
#    config,
#)

# Output population
output_population = network.outputs["output"]
output_population.record("spikes")

nest.run(20.0)

print(output_population.get_data("spikes").segments[-1].spiketrains)

# Generated projections are available individually:
#
# network.projections["linear_0:exc"]
# network.projections["linear_0:inh"]
