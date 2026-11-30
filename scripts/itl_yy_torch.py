from copy import deepcopy
import dataclasses
from functools import partial

import hxtorch.spiking as hxsnn
import jax
import jax.numpy as jnp
import jaxsnn
import jaxsnn.event
import nir
import nirtorch
import norse.torch as norse
import numpy as np
import optax
import pandas as pd
import snntorch.import_nir
import torch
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

if jax.devices()[0].platform == "gpu":
    device = "gpu"
else:
    device = "cpu"

jax.config.update("jax_enable_x64", True)

lr = 1e-4
lr_decay = 0.98
n_epochs = 50
dt = 2.5e-4
small_dt = False
if small_dt:
    dt = dt / 10
    small_dt_str = "_small_dt"
else:
    small_dt_str = ""
dt_ms = dt * 1e3


def apply_norse(data, model):
    """
    apply an input data batch to the norse model
    """
    state = None
    lif1 = []
    out = []
    results = {}
    for t in data:
        z, state = model(t, state)
        out.append(z)
        lif1.append(state["lif1_spk"])

    results["lif2"] = torch.stack(out)
    results["lif1"] = torch.stack(lif1)
    return results


def get_back_end_model(nir_graph, back_end):
    if back_end == "Norse":
        model = norse.from_nir(nir_graph, dt=dt_ms)
        apply = apply_norse
    elif back_end == "snnTorch":
        this_nir_graph = deepcopy(nir_graph)

        # change R and scale weights
        r1 = this_nir_graph.nodes["lif1"].tau_mem[0] / dt_ms
        r2 = this_nir_graph.nodes["lif2"].tau_mem[0] / dt_ms
        this_nir_graph.nodes["lif1"].r = r1
        this_nir_graph.nodes["lif2"].r = r2
        for key, node in this_nir_graph.nodes.items():
            if hasattr(node, "weight"):
                if key == "syn2":
                    node.weight = node.weight / r2
                else:
                    node.weight = node.weight / r1
        model = snntorch.import_nir.import_from_nir(this_nir_graph, dt=dt_ms)
        apply = apply_norse
    elif back_end == "hxtorch":
        this_nir_graph = deepcopy(nir_graph)

        cfg = hxsnn.ConversionConfig(
            dt=dt,
            mock=True,
        )
        model = hxsnn.from_nir(this_nir_graph, cfg)

        def apply(data, model):
            return model({"inp": data})
    else:
        raise NotImplementedError(f"back_end {back_end} not supported yet.")
    return model, apply


def test(nir_graph, back_end, jaxsnn_testset, jaxsnn_topo):
    """
    Evaluates the accuracy of a SNN model converted from a NIRGraph
    """

    acc_sum = 0
    jaxsnn_batch, jaxsnn_target = jaxsnn_testset
    model, apply = get_back_end_model(nir_graph, back_end)

    for i, target in enumerate(jaxsnn_target):
        if back_end == "snnTorch":
            model, apply = get_back_end_model(
                nir_graph, back_end
            )  # snntorch model behält seinen state lol

        jaxsnn_data = {key: value[i] for key, value in jaxsnn_batch.items()}
        nir_data = jaxsnn.event.to_nir_data(jaxsnn_data, jaxsnn_topo)
        back_end_data = nirtorch.from_nir_data(nir_data, dt=dt)

        with torch.no_grad():  # no torch grads needed, avoids keeping graphs
            test_out = apply(back_end_data["inp"], model)

        first_spike = torch.argmax(test_out["lif2"], dim=0)
        has_one = test_out["lif2"].any(dim=0)
        preds = torch.argmin(
            torch.where(has_one, first_spike, torch.tensor(float("inf"))),
            dim=1,
        )
        labels = torch.from_numpy(np.array(jnp.argmin(target, axis=1)))
        acc = (preds == labels).float().mean()
        acc_sum += acc.item()
    return acc_sum / len(jaxsnn_target)


def test_jaxsnn(nir_graph, testset_batched):
    tau_mem = nir_graph.nodes["lif1"].tau_mem[0] * 1e-3
    jaxsnn_cfg = jaxsnn.event.ConversionConfig(
        backprop_method="eventprop",
        compute_rate=False,
        external=False,
        mock=True,
        n_steps={"inp": 5, "lif1": 200, "lif2": 220},
        t_max=2 * tau_mem,
    )
    # breakpoint()
    jaxsnn_topo = jaxsnn.event.from_nir(nir_graph, jaxsnn_cfg)
    init, jaxsnn_apply = jaxsnn_topo.done()
    rng = jax.random.PRNGKey(0)
    params = init(rng)
    loss_fn = partial(
        loss_wrapper, jaxsnn_apply, mse_loss, tau_mem, "lif2", output_size
    )

    test_fn = partial(test_step, loss_fn)
    test_result, test_str = test_fn(params, testset_batched)
    print(f"jaxsnn Test Loss: {test_result[0]:.4f}")
    return test_result[1], jaxsnn_topo


def apply_hw_correction(jaxsnn_out, hw_correction):
    """
    Shift the recorded spike times like tp_03_nir_itl.external_events.
    jaxsnn's ConversionConfig.time_offset is only used by jaxsnn's own
    hardware modules and has no effect in this NIR replay path.
    """
    events = dict(jaxsnn_out)
    for i, key in enumerate(("lif1", "lif2"), start=2):
        spikes = jaxsnn_out[key]
        valid = spikes.idx >= 0
        events[key] = dataclasses.replace(
            spikes,
            time=jnp.where(
                valid,
                jnp.maximum(spikes.time + i * hw_correction, 0.0),
                spikes.time,
            ),
        )
    return events


def itl_train(nir_graph, back_end, trainset, testset):
    tau_mem = nir_graph.nodes["lif1"].tau_mem[0] * 1e-3

    def loss_fn(apply_fn, parameters, batch):
        inputs, target, recording = batch

        first_spike_function = jax.vmap(first_spike, in_axes=(0, None))

        loss_function = jax.vmap(mse_loss, in_axes=(0, 0, None))

        observables = apply_fn(  # internal is broken for observables. just every spike is internal
            inputs,
            parameters,
            recording,
        )
        output_spikes = observables["lif2"].spike.get_internal()
        t_first_spike = first_spike_function(output_spikes, output_size)

        loss_value = jnp.mean(loss_function(t_first_spike, target, tau_mem))

        return loss_value, (t_first_spike, observables, recording)

    rng = jax.random.PRNGKey(0)
    n_train_batches = trainset[1].shape[0]
    scheduler = optax.exponential_decay(lr, n_train_batches, lr_decay)
    optimizer = optax.adam(scheduler)
    jaxsnn_batches, jaxsnn_target = trainset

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
    update_fn = jax.jit(
        partial(update, optimizer, partial(loss_fn, jaxsnn_apply))
    )
    back_end_model = None

    for epoch in range(n_epochs):
        losses = []
        for i in range(jaxsnn_target.shape[0]):
            jaxsnn_in, target = (
                {"inp": jaxsnn_batches["inp"][i]},
                jaxsnn_target[i],
            )

            # Convert NIR graph to back_end model
            back_end_model, back_end_apply = get_back_end_model(
                nir_graph, back_end
            )

            nir_in = jaxsnn.event.to_nir_data(jaxsnn_in, jaxsnn_topo)
            back_end_in = nirtorch.from_nir_data(nir_in, dt=dt)

            # Backend forward pass
            # grads come from jaxsnn (eventprop), torch graph is never used
            with torch.no_grad():
                back_end_out = back_end_apply(
                    back_end_in["inp"], back_end_model
                )

            # Convert output
            nir_out = nirtorch.to_nir_data(
                back_end_out,
                dt=dt,
            )
            jaxsnn_out = jaxsnn.event.from_nir_data(
                nir_out, jaxsnn_topo
            )  # is Spike
            # Training step
            state, (val, _) = update_fn(
                state,
                (jaxsnn_in, target, jaxsnn_out),
            )
            loss, (t_first_spike, observables, recording) = val
            losses.append(loss)

            # Convert back to NIR
            nir_graph = jaxsnn.event.to_nir(jaxsnn_topo, state.params)

        test_acc = test(
            nir_graph,
            back_end,
            jaxsnn_testset=testset,
            jaxsnn_topo=jaxsnn_topo,
        )
        mean_loss = np.mean(losses)
        print(
            f"Epoch {epoch + 1} Train loss: {mean_loss:.4f}, Test acc: {test_acc:.4f}"
        )

    return nir_graph


if __name__ == "__main__":
    back_ends = ["snnTorch", "hxtorch", "Norse"]
    acc_file = f"./yy_accs{small_dt_str}.csv"
    # Get result from jaxsnn training routine, convert via NIR to back end and test accuracy
    for i in range(5):
        print(f"Running test {i + 1}/5")
        nir_path = f"./nir_graphs/yy/test{i + 1}.nir"
        nir_graph0 = nir.read(nir_path)
        tau_mem = nir_graph0.nodes["lif1"].tau_mem[0] * 1e-3
        tau_syn = nir_graph0.nodes["lif1"].tau_syn[0] * 1e-3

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
            train_rng, trainset_size, mirror=True, bias_spike=1e-6
        )
        xy_testset = yinyang_dataset(
            test_rng, testset_size, mirror=True, bias_spike=1e-6
        )

        # Encoding
        input_encoder_batched = jax.jit(
            jax.vmap(
                partial(
                    spatio_temporal_encode,
                    t_late=tau_mem,
                    duplication=1,
                    duplicate_neurons=False,
                )
            )
        )
        target_encoder_batched = jax.jit(
            jax.vmap(
                partial(
                    target_temporal_encode,
                    n_classes=output_size,
                    correct_target_time=0.9 * tau_syn,
                    wrong_target_time=1.1 * tau_syn,
                )
            )
        )

        # Datasets
        trainset = encode(
            xy_trainset, input_encoder_batched, target_encoder_batched
        )
        testset = encode(
            xy_testset, input_encoder_batched, target_encoder_batched
        )
        trainset = ({"inp": trainset[0]}, trainset[1])
        testset = ({"inp": testset[0]}, testset[1])

        trainset_batched = data_loader(trainset, batch_size, rng=train_rng)
        testset_batched = data_loader(testset, batch_size, rng=test_rng)

        jaxsnn_acc, topology = test_jaxsnn(nir_graph0, testset_batched)
        print(f"jaxsnn Test Accuracy: {jaxsnn_acc:.4f}")
        df = pd.read_csv(acc_file)
        df.loc[i, "jaxsnn"] = jaxsnn_acc
        df.to_csv(acc_file, index=False)
        # TODO: put jaxsnn dataset and jaxsnn topo in test fuction and think about implementing support for whole datasets in NIRData
        for back_end in back_ends:
            print(f"Testing back_end: {back_end}")
            if back_end == "jaxsnn":
                acc1 = test_jaxsnn(nir_graph0, testset_batched)[0]
            else:
                acc1 = test(
                    nir_graph0,
                    back_end,
                    jaxsnn_testset=testset_batched,
                    jaxsnn_topo=topology,
                )
            print(f"back_end: {back_end}, Acc before training: {acc1:.4f}")

            nir_graph = itl_train(
                nir_graph0, back_end, trainset_batched, testset_batched
            )
            acc2 = test(
                nir_graph,
                back_end,
                jaxsnn_testset=testset_batched,
                jaxsnn_topo=topology,
            )
            # acc2 = acc1
            df = pd.read_csv(acc_file)
            print(
                f"back_end: {back_end}, Acc before training: {acc1:.4f}, Acc after training: {acc2:.4f}"
            )
            if not isinstance(acc1, torch.Tensor) or not isinstance(
                acc2, torch.Tensor
            ):
                df.loc[i, back_end] = acc1
                df.loc[i, f"{back_end}_ITL"] = acc2
            else:
                df.loc[i, back_end] = acc1.item()
                df.loc[i, f"{back_end}_ITL"] = acc2.item()
            df.to_csv(acc_file, index=False)
