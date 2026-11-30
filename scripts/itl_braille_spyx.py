from copy import deepcopy
from functools import partial

import jax
import jax.numpy as jnp
import jaxsnn
import jaxsnn.event
import nir
import nirtorch
import optax
import pandas as pd
import spyx
import torch
from jaxsnn.event.training import update
from jaxsnn.event.types import OptState

train_data_path = "./braille_dataset/ds_train.pt"
test_data_path = "./braille_dataset/ds_test.pt"

jax.config.update("jax_enable_x64", True)
reg1 = .5e-3
reg2 = 2.5e-6
lr = 1e-3
dt = 1e-4
small_dt = False
if small_dt:
    dt = dt / 10
    small_dt_str = "_small_dt"
else:
    small_dt_str = ""

def apply_spyx(model, data, nir_graph, dt):
    """
    apply an input data batch to the spyx model
    """
    model, (output, state) = spyx.nir.from_nir(nir_graph, data, dt=dt, return_all_states=True)
    out = {"lif2": output, "lif1.lif": state[1][:,:,:40]}
    return out

def get_back_end_model(nir_graph, back_end):
    if back_end == 'Spyx':
        this_nir_graph = deepcopy(nir_graph)
        dt_ms = dt * 1000
        # change R and scale weights
        r1 = this_nir_graph.nodes['lif1.lif'].tau_mem[0] / dt_ms
        r2 = this_nir_graph.nodes['lif2'].tau_mem[0] / dt_ms
        this_nir_graph.nodes['lif1.lif'].r = r1
        this_nir_graph.nodes['lif2'].r = r2

        for key, node in this_nir_graph.nodes.items():
             if hasattr(node, 'weight'):
                if key == 'syn2':
                    node.weight = node.weight / r2
                else:
                    node.weight = node.weight / r1
        model = None
        apply = partial(apply_spyx, nir_graph=this_nir_graph, dt=dt_ms)
    else:
        raise NotImplementedError(f"back_end {back_end} not supported yet.")
    return model, apply


def test(nir_graph, back_end):
    """
    Evaluates the accuracy of a SNN model converted from a NIRGraph
    """

    test_out = {}

    ds_test = torch.load(test_data_path)
    test_batch_size = 140
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=test_batch_size, shuffle=False)
    model, apply = get_back_end_model(nir_graph, back_end)

    for batch, labels in test_loader:
        nir_in = nirtorch.to_nir_data(
            {"input": batch},
            dt=1e-1,
            time_unit=1e-3,
            dimension_order=("batch", "time", "neuron"),
        )
        back_end_in = nirtorch.from_nir_data(
            nir_in,
            dt=dt * 1e3,
            time_unit=1e-3,
        )
        data = jnp.array(back_end_in['input'])
        labels = jnp.array(labels)

        test_out = apply(model=model, data=data)
        preds = test_out['lif2'].sum(0).argmax(1)
        acc = jnp.mean(preds == labels)

    return acc, preds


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
        reg1_loss = reg1 * observables["lif1.lif"].rate.mean()  # L1(mean spikes/neuron)
        reg2_loss = reg2 * (observables["lif1.lif"].rate.sum(axis=1) ** 2).mean()  # L2(total spikes in recurrent layer)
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

    for epoch in range(20):
        print(f"Epoch {epoch + 1}/20")
        epoch_loss = 0.0
        n_batches = 0
        for input, labels in train_loader:
            back_end_model, back_end_apply = get_back_end_model(nir_graph, back_end)

            # Convert input data to NIR and then to back_end and jaxsnn formats
            nir_in = nirtorch.to_nir_data(
                {'input': input},
                dt=1e-1,
                time_unit=1e-3,
                dimension_order=("batch", "time", "neuron")
            )
            back_end_in = nirtorch.from_nir_data(
                nir_in,
                dt=dt*1e3,
                time_unit=1e-3
            )
            jaxsnn_in = jaxsnn.event.from_nir_data(nir_in, jaxsnn_topo)

            # Apply back_end model for forward pass
            back_end_out = back_end_apply(back_end_model, jnp.array(back_end_in["input"])
            )
            # Convert back_end output to NIR and then to jaxsnn format
            nir_out = spyx.nir.to_nir_data(back_end_out, dt=dt*1e3)
            jaxsnn_out = jaxsnn.event.from_nir_data(nir_out, jaxsnn_topo)

            # Update params in jaxsnn and convert back to NIR graph
            state, ((loss, _), _) = update_fn(
                state,
                (jaxsnn_in, jnp.asarray(labels), jaxsnn_out)
            )
            epoch_loss += float(loss)
            n_batches += 1

            nir_graph = jaxsnn.event.to_nir(jaxsnn_topo, state.params)
        intermediate_acc = test(nir_graph, back_end)[0]
        print(f"Mean loss in epoch {epoch+1}: {epoch_loss / n_batches:.4f}")
        print(f"Intermediate accuracy after epoch {epoch+1}: {intermediate_acc:.4f}")

    return nir_graph


if __name__ == "__main__":
    acc_file = f"./braille_accs{small_dt_str}.csv"
    for i in range(5):
        nir_path = f"./nir_graphs/braille/test{i+1}.nir"
        for back_end in ['Spyx']:
            nir_graph0 = nir.read(nir_path)

            print(f"Testing back_end: {back_end}")
            acc1, pred1 = test(nir_graph0, back_end)
            print(f"back_end: {back_end}, Acc before training: {acc1:.4f}")

            nir_graph = itl_train(nir_graph0, back_end)
            acc2, pred2 = test(nir_graph, back_end)
            print(f"back_end: {back_end}, Acc after training: {acc2:.4f}")
            df = pd.read_csv(acc_file)
            try:
                df.loc[i, back_end] = acc1
                df.loc[i, f"{back_end}_ITL"] = acc2
            except AttributeError:
                df.loc[i, back_end] = acc1.item()
                df.loc[i, f"{back_end}_ITL"] = acc2.item()
            df.to_csv(acc_file, index=False)
