import hashlib
import json
import torch


def snapshot(scheduler, out, rank, label):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.hardware_backend.npu.eplb import _ExpertWeightAdapter

    model = scheduler.tp_worker.model_runner.model
    weights = model.routed_experts_weights_of_layer
    layout = get_global_expert_location_metadata().physical_to_logical_map_cpu
    state = {}
    for layer in range(40):
        tensors = _ExpertWeightAdapter(weights, [layer], rank).make_weight_views(
            weights[layer]
        )
        samples = []
        for t in tensors:
            rows = t.view(52, -1)
            cols = (
                torch.linspace(0, rows.shape[1] - 1, 64, dtype=torch.float64)
                .long()
                .to(rows.device)
            )
            samples.append(rows.index_select(1, cols))
        values = torch.cat(samples, dim=1).cpu().numpy()
        ids = layout[layer][rank * 52 : (rank + 1) * 52].tolist()
        state[layer] = [
            (i, hashlib.sha256(row.tobytes()).hexdigest())
            for i, row in zip(ids, values)
        ]
    (out / f"slots-{label}-{rank}.json").write_text(json.dumps(state))
