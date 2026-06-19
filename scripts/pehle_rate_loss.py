import jax
import jax.numpy as jnp


def lif_voltage_current(
    initial_v: jax.Array,
    initial_i: jax.Array,
    dt: jax.Array,
    tau_mem: float,
    tau_syn: float,
    v_leak: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    '''
    Compute the voltage and current of a LIF neuron after a time interval dt,
    given initial voltage and current. The neuron has a leak
    potential v_leak, and the voltage and current decay with time constants tau_mem and tau_syn, respectively. The current is also added to the voltage with a
    coupling factor determined by the time constants.
    '''
    dt = jnp.maximum(dt, 0.0)
    exp_mem = jnp.exp(-dt / tau_mem)
    exp_syn = jnp.exp(-dt / tau_syn)
    shifted_v = initial_v - v_leak
    coupling = tau_syn / (tau_mem - tau_syn)
    new_v = v_leak + shifted_v * exp_mem + initial_i * coupling * (
        exp_mem - exp_syn
    )
    new_i = initial_i * exp_syn
    return new_v, new_i


def lif_interval_maximum(
    initial_v: jax.Array,
    initial_i: jax.Array,
    dt: jax.Array,
    tau_mem: float,
    tau_syn: float,
    v_leak: float = 0.0,
) -> jax.Array:
    dt = jnp.maximum(dt, 0.0)
    end_v, _ = lif_voltage_current(
        initial_v,
        initial_i,
        dt,
        tau_mem,
        tau_syn,
        v_leak,
    )

    shifted_v = initial_v - v_leak
    denom = shifted_v * (tau_mem - tau_syn) + initial_i * tau_syn
    numer = initial_i * tau_mem
    safe_denom = jnp.where(denom > 0.0, denom, 1.0)
    ratio = jnp.where(denom > 0.0, numer / safe_denom, 1.0)
    safe_ratio = jnp.maximum(ratio, 1e-12)
    t_peak = (tau_mem * tau_syn / (tau_mem - tau_syn)) * jnp.log(safe_ratio)
    peak_v, _ = lif_voltage_current(
        initial_v,
        initial_i,
        t_peak,
        tau_mem,
        tau_syn,
        v_leak,
    )
    valid_peak = jnp.logical_and(
        dt > 0.0,
        jnp.logical_and(
            denom > 0.0,
            jnp.logical_and(
                numer > denom,
                jnp.logical_and(
                    jnp.isfinite(t_peak),
                    jnp.logical_and(t_peak > 0.0, t_peak < dt),
                ),
            ),
        ),
    )
    safe_invalid_v = jnp.asarray(-1e6, dtype=peak_v.dtype)
    peak_v = jnp.where(valid_peak, peak_v, safe_invalid_v)
    return jnp.maximum(jnp.maximum(initial_v, end_v), peak_v)


def _single_sample_gated_event_rate_loss(
    hidden_spikes: Spike,
    output_spikes: Spike,
    weights: jax.Array,
    tau_mem: float,
    tau_syn: float,
    t_max: float,
    v_th: float = 1.0,
    v_leak: float = 0.0,
    v_reset: float = 0.0,
    scale: float = 1.0,
) -> jax.Array:
    
    hidden_spikes = hidden_spikes.get_internal().sort(-1)
    hidden_times = hidden_spikes.time
    hidden_idx = hidden_spikes.idx
    hidden_mask = hidden_spikes.internal

    output_spikes = output_spikes.get_internal().sort(-1)
    output_times = output_spikes.time
    output_idx = output_spikes.idx
    output_mask = output_spikes.internal

    next_hidden_mask = jnp.concatenate([
        hidden_mask[1:],
        jnp.array([False], dtype=bool),
    ])
    next_hidden_times = jnp.concatenate([
        hidden_times[1:],
        jnp.array([t_max], dtype=hidden_times.dtype),
    ])
    interval_end_times = jnp.where(
        next_hidden_mask,
        next_hidden_times,
        t_max,
    )

    n_hidden = hidden_times.shape[0]
    n_outputs = weights.shape[1]

    # Map each observed output spike to the hidden-spike interval that contains
    # it. This avoids a nested scan over all output events per interval.
    raw_interval_idx = jnp.searchsorted(hidden_times, output_times, side="right") - 1
    valid_output = jnp.logical_and(
        output_mask,
        jnp.logical_and(
            output_times < t_max,
            jnp.logical_and(
                raw_interval_idx >= 0,
                raw_interval_idx < n_hidden,
            ),
        ),
    )
    safe_interval_idx = jnp.where(valid_output, raw_interval_idx, 0)
    safe_output_idx = jnp.where(valid_output, output_idx, 0)
    interval_spike_hits = jnp.zeros((n_hidden, n_outputs), dtype=jnp.int32)
    interval_spike_hits = interval_spike_hits.at[
        safe_interval_idx,
        safe_output_idx,
    ].max(valid_output.astype(jnp.int32))

    def interval_step(
        carry,
        interval_idx,
    ):

        def process_interval(carry):
            (
                state_time,
                state_v,
                state_i,
                under_sum,
                over_sum,
                under_count,
                over_count,
            ) = carry
            input_time = hidden_times[interval_idx]
            input_idx = hidden_idx[interval_idx]
            next_time = interval_end_times[interval_idx]

            state_v, state_i = lif_voltage_current(
                state_v,
                state_i,
                input_time - state_time,
                tau_mem,
                tau_syn,
                v_leak,
            )
            state_time = input_time
            state_i = state_i + weights[input_idx]
            interval_max = lif_interval_maximum(
                state_v,
                state_i,
                next_time - state_time,
                tau_mem,
                tau_syn,
                v_leak,
            )
            spiked_mask = interval_spike_hits[interval_idx].astype(bool)
            state_v, state_i = lif_voltage_current(
                state_v,
                state_i,
                next_time - state_time,
                tau_mem,
                tau_syn,
                v_leak,
            )
            state_v = jnp.where(
                spiked_mask,
                jnp.asarray(v_reset, dtype=state_v.dtype),
                state_v,
            )
            state_time = next_time

            under_penalty = jax.nn.relu(v_th - interval_max)
            over_penalty = jax.nn.relu(interval_max - v_th)
            under_sum = under_sum + jnp.where(spiked_mask, 0.0, under_penalty)
            over_sum = over_sum + jnp.where(spiked_mask, over_penalty, 0.0)
            under_count = under_count + jnp.where(spiked_mask, 0, 1)
            over_count = over_count + spiked_mask.astype(jnp.int32)

            return (
                state_time,
                state_v,
                state_i,
                under_sum,
                over_sum,
                under_count,
                over_count,
            )

        return jax.lax.cond(
            hidden_mask[interval_idx],
            process_interval,
            lambda x: x,
            carry,
        ), None

    init_carry = (
        jnp.array(0.0, dtype=weights.dtype),
        jnp.zeros(n_outputs, dtype=weights.dtype),
        jnp.zeros(n_outputs, dtype=weights.dtype),
        jnp.zeros(n_outputs, dtype=weights.dtype),
        jnp.zeros(n_outputs, dtype=weights.dtype),
        jnp.zeros(n_outputs, dtype=jnp.int32),
        jnp.zeros(n_outputs, dtype=jnp.int32),
    )

    final_carry, _ = jax.lax.scan(
        interval_step,
        init_carry,
        jnp.arange(hidden_times.shape[0]),
    )
    (
        _, _, _,
        under_sum,
        over_sum,
        under_count,
        over_count,
    ) = final_carry

    # Compute average penalties
    safe_under_count = jnp.where(
        under_count > 0.0,
        under_count,
        1.0,
    )
    safe_over_count = jnp.where(
        over_count > 0.0,
        over_count,
        1.0,
    )
    under_avg = jnp.where(
        under_count > 0.0,
        under_sum / safe_under_count,
        0.0,
    )
    over_avg = jnp.where(
        over_count > 0.0,
        over_sum / safe_over_count,
        0.0,
    )
    # spike_count = spike_count.astype(weights.dtype)
    # targets = targets.astype(weights.dtype)


    # safe_target_rate = jnp.maximum(
    #     jnp.asarray(target_rate, dtype=weights.dtype),
    #     jnp.array(1e-12, dtype=weights.dtype),
    # )

    # Gates
    # under_gate = jax.nn.relu(1.0 - spike_count / safe_target_rate)
    # over_gate = jax.nn.relu(spike_count / safe_target_rate - 1.0)

    # For target rate > 0 we just return upper - lower
    score = over_avg - scale * under_avg
    
    return score


def gated_event_rate_loss(
    hidden_spikes: Spike,
    output_spikes: Spike,
    weights: jax.Array,
    tau_mem: float,
    tau_syn: float,
    t_max: float,
    v_th: float = 1.0,
    v_leak: float = 0.0,
    v_reset: float = 0.0,
    scale: float = 1.0,
) -> jax.Array:
    single_sample_score = partial(
        _single_sample_gated_event_rate_loss,
        weights=weights,
        tau_mem=tau_mem,
        tau_syn=tau_syn,
        t_max=t_max,
        v_th=v_th,
        v_leak=v_leak,
        v_reset=v_reset,
        scale=scale,
    )

    per_sample_score = jax.vmap(
        single_sample_score,
        in_axes=(0, 0),
    )(
        hidden_spikes,
        output_spikes,
    )
    return per_sample_score