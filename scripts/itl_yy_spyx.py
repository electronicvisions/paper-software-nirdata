from copy import deepcopy
from functools import partial

import jax
import jax.numpy as jnp
import jaxsnn
import jaxsnn.event
import nir
import nirtorch
import numpy as np
import optax
import pandas as pd
import spyx
import spyx.nir
from jax import random
from jaxsnn.base.dataset import data_loader, yinyang_dataset
from jaxsnn.event.encode import (
    encode,
    spatio_temporal_encode,
    target_temporal_encode,
)
from jaxsnn.event.loss import first_spike, mse_loss
from jaxsnn.event.training import update
from jaxsnn.event.types import OptState
from jaxsnn.examples.event.utils import loss_wrapper, test_step

jax.config.update("jax_enable_x64", True)

back_end = "Spyx"
lr = 1e-4
lr_decay = 0.98
n_epochs = 20
dt = 2.5e-4
small_dt = False
if small_dt:
    dt = dt / 10
    small_dt_str = "_small_dt"
else:
    small_dt_str = ""
dt_ms = dt * 1e3

def apply_spyx(model, data, nir_graph, dt):
    """
    apply an input data batch to the spyx model
    """
    model, (output, state) = spyx.nir.from_nir(nir_graph, data, dt=dt, return_all_states=True)
    n_hidden = nir_graph.nodes['lif1'].tau_mem.shape[0]
    out = {"lif2": output, "lif1": state[1][..., :n_hidden]}
    return out


def get_back_end_model(nir_graph):
    this_nir_graph = deepcopy(nir_graph)

    # spyx walks the edges from "input" to "output"
    rename = {"inp": "input", "output_lif2": "output"}
    this_nir_graph.nodes = {rename.get(k, k): v for k, v in this_nir_graph.nodes.items()}
    this_nir_graph.edges = [(rename.get(s, s), rename.get(d, d)) for s, d in this_nir_graph.edges]

    # change R and scale weights
    r1 = this_nir_graph.nodes['lif1'].tau_mem[0] / dt_ms
    r2 = this_nir_graph.nodes['lif2'].tau_mem[0] / dt_ms
    this_nir_graph.nodes['lif1'].r = r1
    this_nir_graph.nodes['lif2'].r = r2
    for key, node in this_nir_graph.nodes.items():
        if hasattr(node, 'weight'):
            if key == 'syn2':
                node.weight = node.weight / r2
            else:
                node.weight = node.weight / r1
    model = None
    apply = partial(apply_spyx, nir_graph=this_nir_graph, dt=dt_ms)
    return model, apply


def test(nir_graph, jaxsnn_testset, jaxsnn_topo):
    """
    Evaluates the accuracy of a SNN model converted from a NIRGraph
    """
    acc_sum = 0
    jaxsnn_batch, jaxsnn_target = jaxsnn_testset
    model, apply = get_back_end_model(nir_graph)

    for i, target in enumerate(jaxsnn_target):
        jaxsnn_data = {key: value[i] for key, value in jaxsnn_batch.items()}
        nir_data = jaxsnn.event.to_nir_data(jaxsnn_data, jaxsnn_topo)
        back_end_data = nirtorch.from_nir_data(nir_data, dt=dt)

        test_out = apply(model, jnp.array(back_end_data["inp"].numpy()))

        first_spike_idx = jnp.argmax(test_out["lif2"], axis=0)
        has_one = test_out["lif2"].any(axis=0)
        preds = jnp.argmin(jnp.where(has_one, first_spike_idx, jnp.inf), axis=1)
        labels = jnp.argmin(target, axis=1)
        acc_sum += jnp.mean(preds == labels).item()
    return acc_sum / len(jaxsnn_target)


def test_jaxsnn(nir_graph, testset_batched):
    tau_mem = nir_graph.nodes['lif1'].tau_mem[0] * 1e-3
    jaxsnn_cfg = jaxsnn.event.ConversionConfig(
        backprop_method="eventprop",
        compute_rate=False,
        external=False,
        mock=True,
        n_steps={"inp": 5, "lif1": 200, "lif2": 220},
        t_max=2*tau_mem,
    )
    jaxsnn_topo = jaxsnn.event.from_nir(nir_graph, jaxsnn_cfg)
    init, jaxsnn_apply = jaxsnn_topo.done()
    rng = jax.random.PRNGKey(0)
    params = init(rng)
    loss_fn = partial(
        loss_wrapper, jaxsnn_apply, mse_loss,
        tau_mem, "lif2", output_size)

    test_fn = partial(test_step, loss_fn)
    test_result, test_str = test_fn(params, testset_batched)
    print(f"jaxsnn Test Loss: {test_result[0]:.4f}")
    return test_result[1], jaxsnn_topo


def itl_train(nir_graph, trainset, testset):
    tau_mem = nir_graph.nodes['lif1'].tau_mem[0] * 1e-3

    def loss_fn(apply_fn, parameters, batch):
        inputs, target, recording = batch

        first_spike_function = jax.vmap(first_spike, in_axes=(0, None))
        loss_function = jax.vmap(mse_loss, in_axes=(0, 0, None))

        observables = apply_fn(inputs, parameters, recording)
        output_spikes = observables["lif2"].spike.get_internal()
        t_first_spike = first_spike_function(output_spikes, output_size)

        loss_value = jnp.mean(loss_function(t_first_spike, target, tau_mem))
        return loss_value, (t_first_spike, observables, recording)

    rng = jax.random.PRNGKey(0)
    n_train_batches = trainset[1].shape[0]
    scheduler = optax.exponential_decay(lr, n_train_batches, lr_decay)
    optimizer = optax.adam(scheduler)
    jaxsnn_batch, jaxsnn_target = trainset

    jaxsnn_cfg = jaxsnn.event.ConversionConfig(
        backprop_method="eventprop",
        compute_rate=False,
        external=True,
        mock=True,
        n_steps={"inp": 5, "lif1": 300, "lif2": 350},
        t_max=2 * tau_mem,
    )

    jaxsnn_topo = jaxsnn.event.from_nir(nir_graph, jaxsnn_cfg)
    init, jaxsnn_apply = jaxsnn_topo.done()
    params = init(rng)
    state = OptState(optimizer.init(params), params, rng)
    update_fn = jax.jit(partial(update, optimizer, partial(loss_fn, jaxsnn_apply)))

    for epoch in range(n_epochs):
        losses = []
        for i in range(jaxsnn_target.shape[0]):
            jaxsnn_in, target = {'inp': jaxsnn_batch['inp'][i]}, jaxsnn_target[i]

            # Convert NIR graph to spyx model
            back_end_model, back_end_apply = get_back_end_model(nir_graph)

            nir_in = jaxsnn.event.to_nir_data(jaxsnn_in, jaxsnn_topo)
            back_end_in = nirtorch.from_nir_data(nir_in, dt=dt)

            # Spyx forward pass, grads come from jaxsnn (eventprop)
            back_end_out = back_end_apply(back_end_model, jnp.array(back_end_in["inp"].numpy()))

            # Convert output
            nir_out = spyx.nir.to_nir_data(back_end_out, dt=dt_ms)
            jaxsnn_out = jaxsnn.event.from_nir_data(nir_out, jaxsnn_topo)

            # Training step
            state, (val, _) = update_fn(state, (jaxsnn_in, target, jaxsnn_out))
            loss, (t_first_spike, observables, recording) = val
            losses.append(loss)

            # Convert back to NIR
            nir_graph = jaxsnn.event.to_nir(jaxsnn_topo, state.params)

        test_acc = test(nir_graph, jaxsnn_testset=testset, jaxsnn_topo=jaxsnn_topo)
        mean_loss = np.mean(losses)
        print(f"Epoch {epoch+1} Train loss: {mean_loss:.4f}, Test acc: {test_acc:.4f}")

    return nir_graph


if __name__ == "__main__":
    acc_file = f"./yy_accs{small_dt_str}.csv"
    print(f"Saving accuracies to {acc_file}")
    for i in range(5):
        print(f"Running test {i+1}/5")
        nir_path = f'./nir_graphs/yy/test{i+1}.nir'

        nir_graph0 = nir.read(nir_path)
        tau_mem = nir_graph0.nodes['lif1'].tau_mem[0] * 1e-3
        tau_syn = nir_graph0.nodes['lif1'].tau_syn[0] * 1e-3

        trainset_size = 4992
        testset_size = 2944
        batch_size = 64

        t_max = 4.0 * tau_syn
        input_size = 5
        output_size = 3

        # Define trainset and testset
        rng = random.PRNGKey(i)
        param_rng, train_rng, test_rng = random.split(rng, 3)
        xy_trainset = yinyang_dataset(
            train_rng, trainset_size, mirror=True, bias_spike=1e-6)
        xy_testset = yinyang_dataset(
            test_rng, testset_size, mirror=True, bias_spike=1e-6)

        # Encoding
        input_encoder_batched = jax.jit(jax.vmap(partial(
            spatio_temporal_encode,
            t_late=tau_mem, duplication=1, duplicate_neurons=False)))
        target_encoder_batched = jax.jit(jax.vmap(partial(
            target_temporal_encode,
            n_classes=output_size,
            correct_target_time=0.9*tau_syn,
            wrong_target_time=1.1*tau_syn
        )))

        # Datasets
        trainset = encode(
            xy_trainset, input_encoder_batched, target_encoder_batched)
        testset = encode(
            xy_testset, input_encoder_batched, target_encoder_batched)
        trainset = ({"inp": trainset[0]}, trainset[1])
        testset = ({"inp": testset[0]}, testset[1])

        trainset_batched = data_loader(trainset, batch_size, rng=train_rng)
        testset_batched = data_loader(testset, batch_size, rng=test_rng)

        jaxsnn_acc, topology = test_jaxsnn(nir_graph0, testset_batched)
        print(f"jaxsnn Test Accuracy: {jaxsnn_acc:.4f}")

        print(f"Testing back_end: {back_end}")
        acc1 = test(nir_graph0, jaxsnn_testset=testset_batched, jaxsnn_topo=topology)
        print(f"back_end: {back_end}, Acc before training: {acc1:.4f}")

        nir_graph = itl_train(nir_graph0, trainset_batched, testset_batched)
        acc2 = test(nir_graph, jaxsnn_testset=testset_batched, jaxsnn_topo=topology)
        print(f"back_end: {back_end}, Acc before training: {acc1:.4f}, Acc after training: {acc2:.4f}")

        df = pd.read_csv(acc_file)
        df.loc[i, "jaxsnn"] = jaxsnn_acc
        df.loc[i, back_end] = acc1
        df.loc[i, f"{back_end}_ITL"] = acc2
        df.to_csv(acc_file, index=False)
