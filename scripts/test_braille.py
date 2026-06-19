# Problem: grad=0, loss is constant (maybe loss ist not backpropable)
# --> Use loss of EA c\

# this introduced a rate observable which we use together with the rate loss function
# maybe grad is 0 because some rates are 0
from functools import partial

import jax.numpy as jnp
from jax import random

import jax
import torch
import optax
import numpy as np

import nir
import nirtorch
import jaxsnn
from jaxsnn.event.custom_lax import scan
from jaxsnn.event.training import epoch, update
from jaxsnn.examples.event.utils import loss_wrapper, loss_wrapper2, test_step, test_step2
from jaxsnn.event.loss import mse_loss, rate_loss
from jaxsnn.event.types import OptState
from jaxsnn.event.modules import Source, LIF, LIFParameters, Linear
from jaxsnn.event.topology import Topology


input_size = 25
lif_params = LIFParameters(
    v_th=0.6,
    v_leak=0.0,
    v_reset=0.0,
    tau_syn=10e-6,
    tau_mem=20e-6,
)

builder = Topology(
    mock=True,
    t_max=50e-6,
    backprop_method="eventprop",
)

# create modules
builder.add(
    {
        "input": Source(
            size=input_size,
        ),
        "lif1.lif": LIF(
            size=50,
            n_steps=300,
            params=lif_params,
            compute_rate=True,
        ),
        "syn1": Linear(
            mean=0.8,
            std=0.5,
            min_delay=0.0,
        ),
        "lif1.syn_rec": Linear(
            mean=0.8,
            std=0.5,
            min_delay=0.0,
        ),
        "syn2": Linear(
            mean=0.8,
            std=0.5,
            min_delay=0.0,
        ),
        "lif2": LIF(
            size=50,
            n_steps=300,
            params=lif_params,
            compute_rate=True,
        ),
    }
)

# connect modules
builder.connect(
    [
        ("input", "syn1"),
        ("syn1", "lif1.lif"),
        ("lif1.lif", "lif1.syn_rec"),
        ("lif1.syn_rec", "lif1.lif"),
        ("lif1.lif", "syn2"),
        ("syn2", "lif2"),
    ]
)
builder.graph.nodes['input']["module"].n_steps = 30
init_fn, apply_fn = builder.done()

log = jaxsnn.get_logger("jaxsnn.examples.event.yinyang_analytical")

nir_model = nir.read("/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/braille_noDelay_noBias_subtract.nir")
# affine -> linear
for node_key, node in nir_model.nodes.items():
    if isinstance(node, nir.Affine):
        nir_model.nodes[node_key] = nir.Linear(
            weight=100*node.weight)
    try:
        print(node_key, type(node))
        print(np.mean(nir_model.nodes[node_key].weight), np.std(nir_model.nodes[node_key].weight))
    except:
        pass
breakpoint()

dt = 1e-4
config = jaxsnn.event.utils.from_nir.ConversionConfig(
    t_max=256*dt, n_steps={"input": 20, "lif1.lif": 90, "lif2": 100}, backprop_method="eventprop", compute_rate=True)  # TODO: set tmax
jaxsnn_topo = jaxsnn.event.from_nir(nir_model, config)
jax.debug.breakpoint()

train_data_path = "/einc/prod/users/bkroehs/projects/paper/nirdata/braille_dataset/ds_train.pt"
test_data_path = "/einc/prod/users/bkroehs/projects/paper/nirdata/braille_dataset/ds_test.pt"
ds_train = torch.load(train_data_path)
nir_data = nirtorch.to_nir_data({"input": ds_train[:][0]}, dt=dt, shape=("B", "T", "N"))
train_labels = jnp.asarray(ds_train[:][1])
jaxsnn_trainset = (jaxsnn.event.from_nir_data(nir_data, builder), train_labels)
ds_test = torch.load(test_data_path)
nir_data = nirtorch.to_nir_data({"input": ds_test[:][0]}, dt=dt, shape=("B", "T", "N"))

test_labels = jnp.asarray(ds_test[:][1])
jaxsnn_testset = (jaxsnn.event.from_nir_data(nir_data, builder), test_labels)
trainset = jaxsnn_trainset
testset = jaxsnn_testset

batch_size = 64
lr = 0.005
lr_decay = 0.99
tau_syn = 0.0002
tau_mem = 0.0002
output_size = 7
n_train_batches = len(ds_train[1]) // batch_size
epochs = 50

rng = random.PRNGKey(1234)
    
init, apply_fn = jaxsnn_topo.done()
weights = init(jax.random.PRNGKey(0))

scheduler = optax.exponential_decay(
    lr, n_train_batches, lr_decay)
optimizer = optax.chain(
    # optax.scale(1.0 / tau_syn),
    optax.adam(scheduler))
opt_state = optimizer.init(weights)
def loss_fn(weights, batch, n_outputs=output_size):
    inputs, target = batch
    target_one_hot = jax.nn.one_hot(target, n_outputs)
    observables = apply_fn(
        inputs,
        weights,
    )
    spike_count = observables["lif2"].rate
    # jax.debug.breakpoint()
    count_factor = 1000.0
    rloss = rate_loss(
        spike_count,
        target_one_hot,
        count_factor,
    )
    return rloss, (spike_count, observables)
# define loss and update function
# loss_fn = partial(
#     loss_wrapper2, apply_fn, mse_loss,
#     tau_mem, "lif2", output_size)

update_fn = jax.jit(partial(update, optimizer, loss_fn))
test_fn = partial(test_step2, loss_fn)
epoch_fn = partial(
    epoch,
    update_fn,
    test_fn,
    trainset,
    testset,
    batch_size,
    batch_size,
)

# iterate over epochs
res = scan(
    epoch_fn,
    OptState(opt_state, weights, rng),
    jnp.arange(epochs, dtype=int),
)
state, (test_result, weights_over_time, duration) = res

# save experiment data
acc = round(test_result[1][-1], 3)
log.info(f"Max acc: {acc} after {epochs} epochs")
