import nirtorch
from torch import stack
import numpy as np

import jax.numpy as jnp
from jax import random
import jaxsnn
import matplotlib.pyplot as plt
import norse.torch as norse

from jaxsnn.event import (
    ConversionConfig,
    from_nir,
)
from jaxsnn.event.modules import (
    LIF,
    LIFParameters,
    Linear,
    Source,
)
from jaxsnn.event.topology import Topology
from jaxsnn.event.types import Spike

import hxtorch.spiking as hxsnn


print("Creating jaxsnn model...")
rng = random.PRNGKey(0)
x = float(random.uniform(rng, shape=(), minval=2.0, maxval=3.0))
x=2
params = LIFParameters(v_reset=-0.0, v_th=1.0,
                        tau_mem=1e-2, tau_syn=5e-3)

builder = Topology(t_max=4.0 * params.tau_syn, enable_recording=True)

builder.add(
    {
        "input": Source(1),
        "lif": LIF(
            1,
            100,
            params,
            recording_domain=(0, 4.0 * params.tau_syn, 1e-4),
        ),
        "syn1": Linear(
            mean=x,
            std=0.,
            min_delay=0.000,
        ),
        
    }
)

builder.connect(
    [
        ("input", "syn1"),
        ("syn1", "lif")
    ]
)
builder.graph.nodes['input']["module"].n_steps = 10

# Create a NIR graph that matches the LIF model and convert it
# to jaxsnn init/apply functions
# nir_graph = nir.NIRGraph(
#     nodes={
#         "input": nir.Input(input_type=np.array([2])),
#         "linear": nir.Linear(weight=np.array([[x]*2]*3)),
#         "lif": nir.CubaLIF(
#             tau_mem=np.array([params.tau_mem * 1e3]*3),
#             tau_syn=np.array([params.tau_syn * 1e3]*3),
#             r=np.array([1]*3),
#             v_leak=np.array([params.v_leak]*3),
#             v_reset=np.array([params.v_reset]*3),
#             v_threshold=np.array([params.v_th]*3)
#         ),
#         "output": nir.Output(output_type=np.array([3]))
#     },
#     edges=[
#         ("input", "linear"),
#         ("linear", "lif"),
#         ("lif", "output")
#     ]
# )

jaxsnn_init, (_, jaxsnn_apply) = builder.done()
weights = jaxsnn_init(rng)
nir_graph = jaxsnn.event.to_nir(builder, weights)
print(nir_graph)
config = ConversionConfig(
    t_max=4 * params.tau_syn,
    n_steps={"input": 10, "lif": 100},
)
nir_topology = from_nir(nir_graph, config)
# nir_graph.nodes['lif'].tau_mem = np.asarray(params.tau_mem)
# nir_graph.nodes['lif'].tau_syn = np.asarray(params.tau_syn)
nir_init, nir_apply = nir_topology.done()

input_spikes = {
    "input": Spike(
        time=jnp.array([[0.0, 1e-3, 2e-3, 3e-3, 4e-3]]),
        idx=jnp.array([[0, 0, 0, 0, 0]]),
        current=jnp.array([[0.0, 0.0, 0.0, 0.0, 0.0]]),
        layer_idx=jnp.array([[0, 0, 0, 0, 0]]),
        internal=jnp.array([[True, True, True, True, True]]),
    )
}

# jaxsnn model without NIR

weights = jaxsnn_init(rng)

jaxsnn_output, jaxsnn_recording = jaxsnn_apply(input_spikes, weights)

# NORSE RUN
dt = 1e-1
norse_model = norse.from_nir(nir_graph, dt=dt)

def apply(model, data):
    """
    apply an input data batch to the norse model
    """
    state = None
    v = []
    i_syn = []
    out = []

    for i, t in enumerate(data):
        z, state = model(t, state)
        out.append(z)
        i_syn.append(state['lif'][0].v)
        v.append(state['lif'][1].v)
        # breakpoint()
    spk_out = stack(out)
    v = stack(v)
    i = stack(i_syn)
    return spk_out, v, i

nir_data = jaxsnn.event.to_nir_data(input_spikes, builder)

cfg = hxsnn.ConversionConfig(dt=1e-4)
hxtorch_network = hxsnn.from_nir(nir_graph, cfg)

for scaling in [1]:
    norse_data = nirtorch.from_nir_data(nir_data, dt, time_unit=1e-3)
    print(norse_data['input'].shape)
    test_out, v, i = apply(norse_model, norse_data['input'])
    print("NORSE output shape:", test_out.shape)
    # print("JAXSNN output:", jaxsnn_output["lif"].spike)
    print("NORSE output:", test_out.sum())
    plt.clf()
    plt.figure(figsize=(8, 10))
    plt.subplot(4, 1, 1)
    plt.title("spike times (jaxsnn)")
    out_mask = jaxsnn_output["lif"].spike.internal[0] == True
    plt.scatter(np.array(jaxsnn_output["lif"].spike.time[0][~out_mask]), np.array(jaxsnn_output["lif"].spike.idx[0][~out_mask]), label="out")
    plt.scatter(np.array(jaxsnn_output["lif"].spike.time[0][out_mask]), np.array(jaxsnn_output["lif"].spike.idx[0][out_mask]), label="in")
    plt.xlim(0, 4 * params.tau_syn)

    plt.subplot(4, 1, 2)
    plt.title("LIF state (jaxsnn)")
    plt.plot(jaxsnn_recording["lif"].time[0], jaxsnn_recording["lif"].layer_state.V[0], label="V")
    plt.plot(jaxsnn_recording["lif"].time[0], jaxsnn_recording["lif"].layer_state.I[0], label="I")
    plt.legend()

    # NORSE
    plt.subplot(4, 1, 3)
    plt.title("LIF state (NORSE)")
    # plt.imshow(test_out[0].detach().numpy())
    plt.plot(v[:, 0].detach().numpy(), label="V")
    plt.plot(i[:, 0].detach().numpy(), label="I")
    plt.legend()
    # plt.xlim(0, 4 * params.tau_syn/dt)

    # HXTORCH
    hxtorch_data = nirtorch.from_nir_data(nir_data, dt=1e-4)
    hxtorch_output = hxtorch_network(hxtorch_data)
    print("HXTORCH output shape:", hxtorch_output["lif"].shape)
    plt.subplot(4, 1, 4)
    plt.title("spikes (HXTORCH)")
    plt.imshow(hxtorch_output["lif"][:,0].detach().T.numpy(), aspect=14)
    # plt.plot(hxtorch_output["lif"].time[0], hxtorch_output["lif"].layer_state.V[0], label="V")
    # plt.plot(hxtorch_output["lif"].time[0], hxtorch_output["lif"].layer_state.I[0], label="I")
    # plt.xlim(xmin=0, xmax=4 * params.tau_syn/1e-4)
   
    plt.show() 
    plt.savefig("results/debug_conversion.png")
