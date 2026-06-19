# bad acc in jaxsnn:
#   * implement R in jaxsnn
#   * correct regularization

# bad acc in norse:
#   * check conversion with minimal example

from functools import partial
from itertools import combinations, product
import random as pyrandom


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
from jaxsnn.event.types import OptState, Spike
from jaxsnn.event.modules import Source, LIF, LIFParameters, Linear
from jaxsnn.event.topology import Topology

import pandas as pd

def train(params, epochs):
    log = jaxsnn.get_logger("jaxsnn.examples.event.yinyang_analytical")
    input_size = 12
    hidden_size = 40
    output_size = 7

    mean1, std1, mean2, std2, mean3, std3, tau_m1, tau_m2, r, reg1, reg2, lr = params


    lif_params_hid = LIFParameters(
        v_th=1,
        v_leak=0.0,
        v_reset=0.0,
        tau_syn=tau_m1/2,
        tau_mem=tau_m1,
    )
    lif_params_out = LIFParameters(
        v_th=1.0,
        v_leak=0.0,
        v_reset=0.0,
        tau_syn=tau_m2/2,
        tau_mem=tau_m2,
    )
    dt = 1e-4
    t_max = 256 * dt
    min_delay = dt
    builder = Topology(
        mock=True,
        t_max=t_max,
        backprop_method="eventprop",
    )
    seed = np.random.randint(0, 2**31 - 1)
    rng = random.PRNGKey(seed)

    n_steps_input = 1020
    n_steps_hidden = 1000 + n_steps_input
    n_steps_output = 1000 + n_steps_hidden

    # create modules
    builder.add(
        {
            "input": Source(
                size=input_size,
            ),
            "syn1": Linear(
                mean=mean1,
                std=std1,
                min_delay=min_delay,
                distribution="gaussian",
            ),
            "lif1.lif": LIF(
                size=hidden_size,
                n_steps=n_steps_hidden,
                params=lif_params_hid,
                compute_rate=True,
            ),
            "lif1.syn_rec": Linear(
                mean=mean2,
                std=std2,
                min_delay=min_delay,
                distribution="gaussian",
            ),
            "syn2": Linear(
                mean=mean3,
                std=std3,
                min_delay=min_delay,
                distribution="gaussian",
            ),
            "lif2": LIF(
                size=output_size,
                n_steps=n_steps_output,
                params=lif_params_out,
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
    builder.graph.nodes['input']["module"].n_steps = n_steps_input
    init_fn, apply_fn = builder.done()
    params = init_fn(jax.random.PRNGKey(0))

    def loss_fn(weights, batch, output_size=output_size, output_node="lif2"):
        inputs, target = batch
        observables = apply_fn(
            inputs,
            weights,
        )
        # count_factor = 1
        spike_count = observables[output_node].rate
        # centered_spike_count = spike_count - spike_count.mean(axis=1, keepdims=True)

        target_one_hot = jax.nn.one_hot(target, output_size)
        # target_count = jnp.ones_like(spike_count) * 10 + target_one_hot * 290
        # loss = rate_loss(
        #     spike_count,
        #     target_count,
        #     count_factor,
        # )
        ce_loss = optax.softmax_cross_entropy(
            spike_count,
            target_one_hot,
        ).mean()

        reg1_loss = reg1 * (observables["lif1.lif"].rate.sum() + observables["lif2"].rate.sum()) / (hidden_size + output_size)  # L1(mean spikes/neuron)
        reg2_loss = reg2 * observables["lif1.lif"].rate.sum() # L2(total spikes in recurrent layer)
        loss = ce_loss + reg1_loss + reg2_loss
        return loss, (spike_count, observables)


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
    batch_size = 64
    lr_decay = 0.99
    n_train_batches = len(ds_train[:][1]) // batch_size

    rng = random.PRNGKey(1234)
        

    scheduler = optax.exponential_decay(
        lr, n_train_batches, lr_decay)
    optimizer = optax.chain(
        # optax.scale(1.0 / tau_syn),
        optax.adam(scheduler))
    opt_state = optimizer.init(params)

    update_fn = jax.jit(partial(update, optimizer, loss_fn))
    test_fn = partial(test_step2, loss_fn)
    epoch_fn = partial(
        epoch,
        update_fn,
        test_fn,
        jaxsnn_trainset,
        jaxsnn_testset,
        batch_size,
        batch_size,
    )

    # iterate over epochs
    res = scan(
        epoch_fn,
        OptState(opt_state, params, rng),
        jnp.arange(epochs, dtype=int),
    )
    state, (test_result, weights_over_time, duration) = res

    # # save experiment data
    acc_mean = round(test_result[1][-5:-1].mean(), 3)
    acc_std = round(test_result[1][-5:-1].std(), 3)
    log.info(f"Max acc: {acc_mean} ± {acc_std} after {epochs} epochs")

    # with open("/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/best_acc.txt", "r") as f:
    #     best_acc = float(f.read())

    # if acc_mean > best_acc:
    with open("/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/best_acc.txt", "w") as f:
        f.write(str(acc_mean))
    log.info(f"New best accuracy: {acc_mean} ± {acc_std}")
    nir_graph = jaxsnn.event.to_nir(topology=builder, params=state.weights)
    nir.write("/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/best_acc_graph.nir", nir_graph)

    return acc_mean, acc_std


def grid(repetitions, epochs, file):
    """Perform a grid search over hyperparameters for an arbitrary experiment.
    Args:
        experiment: A function that takes a dictionary of hyperparameters and
            performs an experiment.
        repetitions: The number of times to repeat each experiment per
            combination of hyperparameters.
        file: A file object to write the results to.
    """

    # mean1 = [-.2, -0.1, 0]
    # std1 = [.4, .8, 1.2, 1.6]
    # mean2 = [-.2, -.1, 0]
    # std2 = [.1, .2, .4]
    # mean3 = [0, 0.2, 0.4]
    # std3 = [.1, .2, .4]

    mean1 = [-.2, 0.]
    mean2 = [-.1, 0.]
    mean3 = [0., 0.4, 0.6]
    std1 = [.8]
    std2 = [.2]
    std3 = [.1, .05]


    tau_m1 = [0.0006, 0.0008]
    tau_m2 = [0.0002, 0.0004]
    r = [1]

    regs1 = [5e-4]
    regs2 = [1e-6]
    lr = [0.005]
    
    found = False
    while not found:
        combinations = list(product(mean1, std1, mean2, std2, mean3, std3, tau_m1, tau_m2, r, regs1, regs2, lr))
        params = pyrandom.choice(combinations)
        df = pd.read_csv(file)
        mask = (
            (df["mean1"] == round(params[0], 3)) &
            (df["std1"] == round(params[1], 3)) &
            (df["mean2"] == round(params[2], 3)) &
            (df["std2"] == round(params[3], 3)) &
            (df["mean3"] == round(params[4], 3)) &
            (df["std3"] == round(params[5], 3)) &
            (df["tau_m1"] == round(params[6], 4)) &
            (df["tau_m2"] == round(params[7], 4)) &
            (df["r"] == round(params[8], 1)) &
            (df["reg1"] == round(params[9], 5)) &
            (df["reg2"] == round(params[10], 7)) &
            (df["lr"] == round(params[11], 4))
        )

        n_samples = mask.sum()

        if n_samples > repetitions:
            print(f"Skipping combination as it has already been run {n_samples} times.")
            continue
        found = True

    print(f"Running experiment with mean1={params[0]}, std1={params[1]}, mean2={params[2]}, std2={params[3]}, mean3={params[4]}, std3={params[5]}, tau_m1={params[6]}, tau_m2={params[7]}, r={params[8]}, regs1={params[9]}, regs2={params[10]}, lr={params[11]}")

    combination = [f"{params[0]:.3f}", f"{params[1]:.3f}", f"{params[2]:.3f}", f"{params[3]:.3f}", f"{params[4]:.3f}", f"{params[5]:.3f}",
                   f"{params[6]:.4f}", f"{params[7]:.4f}", f"{params[8]}", f"{params[9]:.5f}", f"{params[10]:.7f}", f"{params[11]:.4f}"]
    acc_mean, acc_std = train(params, epochs)
    line = ",".join(combination + [str(acc_mean), str(acc_std)]) + "\n"
    with open(file, "a", encoding="utf-8") as f:
        f.write(line)

def plot_grid(file, p1="reg1", p2="reg2"):
    import pandas as pd
    import matplotlib.pyplot as plt 

    df = pd.read_csv(file)
    agg = (
        df
        .groupby([p1, p2], as_index=False)
        .agg(
            test_acc_mean=("acc_mean", "mean"),
            test_acc_std=("acc_std", "mean"),
            n_runs=("acc_mean", "size"),
        )
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for param2, g in agg.groupby(p2):
        g = g.sort_values(p1)

        ax.plot(
            g[p1],
            g["test_acc_mean"],
            marker="o",
            label=f"{p2}={param2:g}",
        )

        # only draw bands if std exists
        if g["test_acc_std"].notna().any():
            ax.fill_between(
                g[p1],
                g["test_acc_mean"] - g["test_acc_std"],
                g["test_acc_mean"] + g["test_acc_std"],
                alpha=0.3,
            )

    ax.set_xlabel(p1)
    ax.set_ylabel("Validation accuracy")
    plt.xscale("log")
    ax.legend(title="accuracy")
    filename = file.split("/")[-1].replace(".csv", "")
    plt.savefig(f"/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/{filename}_{p1}_{p2}.png")


def fancy_plot(file):
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # -------------------------------------------------
    # Configuration
    # --------------------------------------------------

    HYPERPARAMS = ["mean1", "mean2", "mean3", "std1", "std2", "std3", "tau_m1", "tau_m2"]
    TARGET = "acc_mean"

    df = pd.read_csv(file)

    # --------------------------------------------------
    # Pairwise heatmaps
    # --------------------------------------------------


    n_params = len(HYPERPARAMS)
    # df_max = df.groupby(HYPERPARAMS, as_index=False)[TARGET].max()

    fig, axes = plt.subplots(
        n_params,
        n_params,
        figsize=(2*n_params, 2*n_params)
    )
    vmin=.8
    vmax=df[TARGET].max()
    for i, p1 in enumerate(HYPERPARAMS):
        for j, p2 in enumerate(HYPERPARAMS):

            ax = axes[i, j]

            # diagonal
            if i == j:
                # ax.hist(df[p1], bins=20)
                ax.set_title(p1)
                df_pair = df.groupby([p1], as_index=False)[TARGET].max()
                sc = ax.scatter(
                    df_pair[p2],
                    df_pair[p1],
                    c=df_pair[TARGET],
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    s=50
                )

            # lower triangle
            elif i > j:
                df_pair = df.groupby([p1, p2], as_index=False)[TARGET].max()
                sc = ax.scatter(
                    df_pair[p2],
                    df_pair[p1],
                    c=df_pair[TARGET],
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    s=50
                )

            # upper triangle removed
            else:
                ax.axis("off")

            if i < n_params - 1:
                ax.set_xticklabels([])

            if j > 0:
                ax.set_yticklabels([])

    plt.tight_layout()

    cbar = fig.colorbar(
        sc,
        ax=axes,
        label="Accuracy"
    )
    plt.savefig(f"/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/fancy.png")

# plot_grid("/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/braille_grid_reg.csv")
# # train((0.000,0.400,-0.200,0.400,0.200,0.400,0.0010,0.0010,1,0.00050,0.0000010,0.0050), epochs=500)
# fancy_plot("/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/braille_grid_all_3000.csv")
# grid(repetitions=4, epochs=2, file="/einc/prod/users/bkroehs/projects/paper/nirdata/scripts/output/braille_grid_all_3000.csv")
train((-0.200,0.800,-0.100,0.200,0.400,0.100,0.0010,0.0040,1,0.00050,0.0000010,0.0050), epochs=500)