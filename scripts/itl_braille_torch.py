import os
from copy import deepcopy
from functools import partial

import hxtorch.spiking as hxsnn
import jax
import jax.numpy as jnp
import jaxsnn
import jaxsnn.event
import nir
import nirtorch
import norse.torch as norse
import optax
import pandas as pd
import snntorch
import torch
from jaxsnn.base.dataset import data_loader
from jaxsnn.event.training import update
from jaxsnn.event.types import OptState
from jaxsnn.examples.event.utils import test_step2

jax.config.update("jax_enable_x64", True)
train_data_path = "./braille_dataset/ds_train.pt"
test_data_path = "./braille_dataset/ds_test.pt"

reg1 = .5e-3
reg2 = 2.5e-6
lr = 1e-3
dt = 1e-4
n_epochs = 20
small_dt = False
if small_dt:
    dt = dt / 10
    small_dt_str = "_small_dt"
else:
    small_dt_str = ""

def apply_loop(back_end, data, model):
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

        if back_end == 'Norse':
            lif1.append(state["lif1_lif_prev_output"])  # Norse
        else:
            lif1.append(model.lif1.spk)  # snnTorch

    results['lif2'] = torch.stack(out)
    results['lif1.lif'] = torch.stack(lif1)
    return results


def get_back_end_model(nir_graph, back_end):
    if back_end == 'Norse':
        model = norse.from_nir(nir_graph, dt=dt * 1e3)
        apply = partial(apply_loop, back_end)
    elif back_end == 'snnTorch':
        this_nir_graph = deepcopy(nir_graph)
        # change R and scale weights
        r1 = this_nir_graph.nodes['lif1.lif'].tau_mem[0] / dt * 1e-3
        r2 = this_nir_graph.nodes['lif2'].tau_mem[0] / dt * 1e-3
        this_nir_graph.nodes['lif1.lif'].r = r1
        this_nir_graph.nodes['lif2'].r = r2

        for key, node in this_nir_graph.nodes.items():
             if hasattr(node, 'weight'):
                if key == 'syn2':
                    node.weight = node.weight / r2
                else:
                    node.weight = node.weight / r1
        model = snntorch.import_nir.import_from_nir(this_nir_graph, dt=dt*1e3)
        apply = partial(apply_loop, back_end)
    elif back_end == 'hxtorch' or back_end == 'BSS2':
        mock = back_end != 'BSS2'
        time_scale = 100 if not mock else 1
        this_nir_graph = deepcopy(nir_graph)
        this_nir_graph.nodes['lif1.lif'].tau_mem = this_nir_graph.nodes['lif1.lif'].tau_mem / time_scale
        this_nir_graph.nodes['lif2'].tau_mem = this_nir_graph.nodes['lif2'].tau_mem / time_scale
        this_nir_graph.nodes['lif1.lif'].tau_syn = this_nir_graph.nodes['lif1.lif'].tau_syn / time_scale
        this_nir_graph.nodes['lif2'].tau_syn = this_nir_graph.nodes['lif2'].tau_syn / time_scale
        cfg = hxsnn.ConversionConfig(
            dt=dt/time_scale,
            mock=mock,
            hw_threshold={"lif1.lif": 115., "lif2": 150.},
            i_synin_gm={"lif1.lif": 600., "lif2": 600.},
            weight_scale={"syn1": 18., "lif1.syn_rec": 18., "syn2": 36.},
        )
        model = hxsnn.from_nir(this_nir_graph, cfg)
        def apply(data, model):
            return model({"input": data})
    else:
        raise NotImplementedError(f"back_end {back_end} not supported yet.")
    return model, apply


def test(nir_graph, back_end):
    """
    Evaluates the accuracy of a SNN model converted from a NIRGraph
    """
    model, apply = get_back_end_model(nir_graph, back_end)

    ds_test = torch.load(test_data_path)
    test_batch_size = 140
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=test_batch_size, shuffle=False)

    for batch, labels in test_loader:
        # Convert input data
        nir_in = nirtorch.to_nir_data(
            {"input": batch},
            dt=1e-1,  # dont change dt here, depends on input data
            time_unit=1e-3,
            dimension_order=("batch", "time", "neuron"),
        )
        back_end_in = nirtorch.from_nir_data(
            nir_in,
            dt=dt * 1e3,
            time_unit=1e-3,
        )
        test_out = apply(back_end_in['input'], model)

        preds = test_out['lif2'].sum(0).argmax(1)
        acc = (preds == labels).float().mean()

    return acc


def test_jaxsnn(nir_graph):
    def loss_fn(weights, batch):
        inputs, target = batch
        observables = jaxsnn_apply(
            inputs,
            weights,
        )
        spike_count = observables["lif2"].rate

        target_one_hot = jax.nn.one_hot(target, 7)
        ce_loss = optax.softmax_cross_entropy(
            spike_count,
            target_one_hot,
        ).mean()
        reg1_loss = reg1 * (observables["lif1.lif"].rate.mean())  # L1(mean spikes/neuron)
        reg2_loss = reg2 * (observables["lif1.lif"].rate.sum(axis=1) ** 2).mean() # L2(total spikes in recurrent layer)
        loss = ce_loss + reg1_loss + reg2_loss
        return loss, (spike_count, observables)

    jaxsnn_cfg = jaxsnn.event.ConversionConfig(
        backprop_method="eventprop",
        compute_rate=True,
        external=False,
        mock=True,
        n_steps={"input": 1020, "lif1.lif": 4020, "lif2": 9020},
        t_max=256e-4,
    )
    jaxsnn_topo = jaxsnn.event.from_nir(nir_graph, jaxsnn_cfg)
    init, jaxsnn_apply = jaxsnn_topo.done()
    rng = jax.random.PRNGKey(0)
    params = init(rng)

    ds_test = torch.load(test_data_path)
    nir_data = nirtorch.to_nir_data({"input": ds_test[:][0]}, dt=1e-4, dimension_order=("batch", "time", "neuron"))
    test_labels = jnp.asarray(ds_test[:][1])
    testset = (jaxsnn.event.from_nir_data(nir_data, jaxsnn_topo), test_labels)
    batch_size_test = 140

    test_fn = partial(test_step2, loss_fn)
    testset_batched = data_loader(testset, batch_size_test, rng=rng)
    test_result, test_str = test_fn(params, testset_batched)
    return test_result[1]

def itl_train(nir_graph, back_end):
    def loss_fn(apply_fn, weights, batch):
        inputs, target, recording = batch
        observables = apply_fn(
            inputs,
            weights,
            recording,
        )
        spike_count = observables["lif2"].rate

        target_one_hot = jax.nn.one_hot(target, 7)
        ce_loss = optax.softmax_cross_entropy(
            spike_count,
            target_one_hot,
        ).mean()
        reg1_loss = reg1 * (observables["lif1.lif"].rate.mean())  # L1(mean spikes/neuron)
        reg2_loss = reg2 * (observables["lif1.lif"].rate.sum(axis=1) ** 2).mean() # L2(total spikes in recurrent layer)
        loss = ce_loss + reg1_loss + reg2_loss
        return loss, (spike_count, observables)

    rng = jax.random.PRNGKey(0)
    optimizer = optax.adam(learning_rate=lr)

    ds_train = torch.load(train_data_path)
    train_batch_size = 64
    train_loader = torch.utils.data.DataLoader(ds_train, batch_size=train_batch_size, shuffle=True)

    jaxsnn_cfg = jaxsnn.event.ConversionConfig(
        backprop_method="eventprop",
        compute_rate=True,
        external=True,
        mock=True,
        n_steps={"input": 1020, "lif1.lif": 4020, "lif2": 9020},
        t_max=256e-4,
    )

    jaxsnn_topo = jaxsnn.event.from_nir(nir_graph, jaxsnn_cfg)
    init, jaxsnn_apply = jaxsnn_topo.done()
    params = init(rng)
    state = OptState(optimizer.init(params), params, rng)
    update_fn = jax.jit(partial(update, optimizer, partial(loss_fn, jaxsnn_apply)))

    for epoch in range(n_epochs):
        print(f"Epoch {epoch+1}/{n_epochs}")
        epoch_loss = 0.0
        n_batches = 0
        for input, labels in train_loader:
            back_end_model, back_end_apply = get_back_end_model(nir_graph, back_end)

            # Convert input data
            nir_in = nirtorch.to_nir_data(
                {"input": input},
                dt=1e-1,
                time_unit=1e-3,
                dimension_order=("batch", "time", "neuron"),
            )
            back_end_in = nirtorch.from_nir_data(
                nir_in,
                dt=dt * 1e3,
                time_unit=1e-3,
            )
            jaxsnn_in = jaxsnn.event.from_nir_data(nir_in, jaxsnn_topo)

            # Backend forward pass
            back_end_out = back_end_apply(back_end_in["input"], back_end_model)

            # Convert output
            nir_out = nirtorch.to_nir_data(
                back_end_out,
                dt=dt * 1e3,
                time_unit=1e-3,
            )
            jaxsnn_out = jaxsnn.event.from_nir_data(nir_out, jaxsnn_topo)

            # Training step
            state, ((loss, _), _) = update_fn(
                state,
                (jaxsnn_in, jnp.asarray(labels), jaxsnn_out),
            )
            epoch_loss += float(loss)
            n_batches += 1

            # Convert back to NIR
            nir_graph = jaxsnn.event.to_nir(jaxsnn_topo, state.params)
        intermediate_acc = test(nir_graph, back_end)
        print(f"Mean loss in epoch {epoch+1}: {epoch_loss / n_batches:.4f}")
        print(f"Intermediate accuracy after epoch {epoch+1}: {intermediate_acc:.4f}")

    return nir_graph


if __name__ == "__main__":
    # Get result from jaxsnn training routine, convert via NIR to back end and test accuracy
    acc_file = f"./braille_accs{small_dt_str}.csv"
    if not os.path.exists(acc_file):
        df = pd.DataFrame(columns=["jaxsnn", "snnTorch", "snnTorch_ITL", "Norse", "Norse_ITL", "hxtorch", "hxtorch_ITL", "Spyx", "Spyx_ITL", "BSS2", "BSS2_ITL"])
        df.to_csv(acc_file, index=False)
    for i in range(5):
        nir_path = f"./nir_graphs/braille/test{i+1}.nir"
        nir_graph0 = nir.read(nir_path)
        print(f"Testing NIR file: {nir_path}")

        nir_graph0 = nir.read(nir_path)

        for back_end in ["hxtorch", "snnTorch", "Norse"]:
            print(f"Testing back_end: {back_end}")
            acc1 = test(nir_graph0, back_end)
            print(f"back_end: {back_end}, Acc before training: {acc1:.4f}")

            nir_graph = itl_train(nir_graph0, back_end)
            acc2 = test(nir_graph, back_end)
            print(f"back_end: {back_end}, Acc before training: {acc1:.4f}, Acc after training: {acc2:.4f}")
            df = pd.read_csv(acc_file)
            if not isinstance(acc1, torch.Tensor) or not isinstance(acc2, torch.Tensor):
                df.loc[i, back_end] = acc1
                df.loc[i, f"{back_end}_ITL"] = acc2
            else:
                df.loc[i, back_end] = acc1.item()
                df.loc[i, f"{back_end}_ITL"] = acc2.item()
            df.to_csv(acc_file, index=False)
