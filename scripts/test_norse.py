
import jaxsnn
import nir
import nirtorch
import norse.torch as norse
import torch
import jaxsnn.event


print(jaxsnn.event.__file__)

def apply(model, data):
    """
    apply an input data batch to the norse model
    """
    state = None
    lif1 = []
    out = []
    results = {}

    for i, t in enumerate(data):
        z, state = model(t, state)
        out.append(z)
        lif1.append(state["lif1_lif_prev_output"])
    results['lif2'] = torch.stack(out)
    results['lif1.lif'] = torch.stack(lif1)
    # hid_rec = torch.stack(hid_rec)
    return results


def test_norse(nir_graph = "/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/best_acc_graph.nir", their_nir_graph = "/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/braille_noDelay_noBias_subtract.nir"):
    if isinstance(nir_graph, str):
        nir_graph = nir.read(nir_graph)
    their_nir_graph = nir.read(their_nir_graph)

    norse_model = norse.from_nir(nir_graph, dt=1e-1)
    their_norse_model = norse.from_nir(their_nir_graph, dt=1e-4)



    test_data_path = "/einc/prod/users/bkroehs/projects/paper/nirdata/braille_dataset/ds_test.pt"
    ds_test = torch.load(test_data_path)
    test_batch_size = 140
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=test_batch_size, shuffle=True)
    acc = 0

    for data, labels in test_loader:
        data = data.swapaxes(0, 1)  # swap batch and time axes
        test_out = apply(norse_model, data)
        their_test_out = apply(their_norse_model, data)
        preds = test_out['lif2'].sum(0).argmax(1)
        their_preds = their_test_out['lif2'].sum(0).argmax(1)
        acc = (preds == labels).float().mean()
        their_acc = (their_preds == labels).float().mean()
        print(f"Accuracy: {acc:.4f}")
        print(f"Their Accuracy: {their_acc:.4f}")


def itl_norse(nir_graph = "/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/best_acc_graph.nir"):
    if isinstance(nir_graph, str):
        nir_graph = nir.read(nir_graph)
    train_data_path = "/einc/prod/users/bkroehs/projects/paper/nirdata/braille_dataset/ds_train.pt"
    ds_train = torch.load(train_data_path)
    train_batch_size = 64
    train_loader = torch.utils.data.DataLoader(ds_train, batch_size=train_batch_size, shuffle=True)
    
    norse_model = norse.from_nir(nir_graph, dt=1e-1)
    
    cfg = jaxsnn.event.ConversionConfig(
        backprop_method="eventprop",
        compute_rate=False,
        external=True,
        n_steps={"input": 1020, "lif1.lif": 1000, "lif2": 1000},
        t_max=256e-4,
    )
    jaxsnn_topo = jaxsnn.event.from_nir(nir_graph, cfg)
    
    for data, labels in train_loader:
        data = data.swapaxes(0, 1)  # swap batch and time axes
        norse_out = apply(norse_model, data)
        nir_out = nirtorch.to_nir_data(norse_out, dt=1e-1, time_unit=1e-3)
        jaxsnn_out = jaxsnn.event.from_nir_data(nir_out, jaxsnn_topo)
    
    return nir_graph


if __name__ == "__main__":
    test_norse()
    nir_graph = itl_norse()
    test_norse(nir_graph)