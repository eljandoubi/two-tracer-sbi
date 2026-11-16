import torch

from tracersbi.flow import ConditionalFlow

CONTEXT = 5


def perturbed_flow(seed=0, scale=0.3, layers=4):
    torch.manual_seed(seed)
    flow = ConditionalFlow(CONTEXT, layers=layers, n_bins=8, hidden=16).double()
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(scale * torch.randn_like(p))
    return flow


def forward_map(flow, u, context):
    for layer in flow.layers:
        u, _ = layer(u, context)
    return u


def test_a_new_flow_is_the_uniform_density_whatever_the_context():
    flow = ConditionalFlow(CONTEXT).double()
    u = torch.rand(20, 2, dtype=torch.float64)
    context = torch.randn(20, CONTEXT, dtype=torch.float64)
    assert flow.log_prob(u, context).abs().max() < 1e-6


def test_inverse_recovers_the_input():
    flow = perturbed_flow()
    u = 0.02 + 0.96 * torch.rand(200, 2, dtype=torch.float64)
    context = torch.randn(200, CONTEXT, dtype=torch.float64)
    z = forward_map(flow, u, context)
    for layer in reversed(flow.layers):
        z, _ = layer.inverse(z, context)
    assert (z - u).abs().max() < 1e-7


def test_log_density_equals_the_log_determinant_of_the_jacobian():
    flow = perturbed_flow(seed=1)
    u = 0.05 + 0.9 * torch.rand(6, 2, dtype=torch.float64)
    context = torch.randn(6, CONTEXT, dtype=torch.float64)
    for i in range(6):
        c = context[i : i + 1]

        def mapping(v, c=c):
            return forward_map(flow, v[None], c)[0]

        jac = torch.autograd.functional.jacobian(mapping, u[i])
        expected = torch.logdet(jac)
        assert abs(expected - flow.log_prob(u[i : i + 1], c)[0]) < 1e-7


def midpoint_grid(count):
    axis = (torch.arange(count, dtype=torch.float64) + 0.5) / count
    aa, bb = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([aa.reshape(-1), bb.reshape(-1)], 1)


def test_density_integrates_to_one_for_random_weights():
    flow = perturbed_flow(seed=2, scale=0.1)
    grid = midpoint_grid(300)
    context = torch.randn(1, CONTEXT, dtype=torch.float64).repeat(len(grid), 1)
    total = flow.log_prob(grid, context).exp().mean()
    assert abs(total - 1.0) < 2e-3


def test_samples_return_their_density_and_follow_it():
    flow = perturbed_flow(seed=3, scale=0.5)
    count = 100000
    context = torch.randn(1, CONTEXT, dtype=torch.float64).repeat(count, 1)
    u, log_q = flow.sample(context, torch.Generator().manual_seed(0))
    assert (flow.log_prob(u, context) - log_q).abs().max() < 1e-6
    inside = (u[:, 0] > 0.2) & (u[:, 0] < 0.6) & (u[:, 1] > 0.3) & (u[:, 1] < 0.9)
    grid = midpoint_grid(400)
    box = (
        (grid[:, 0] > 0.2)
        & (grid[:, 0] < 0.6)
        & (grid[:, 1] > 0.3)
        & (grid[:, 1] < 0.9)
    )
    mass = flow.log_prob(grid, context[:1].repeat(len(grid), 1)).exp()[box].sum()
    mass = mass / len(grid)
    assert abs(inside.double().mean() - mass) < 0.006


def test_the_context_changes_the_density():
    flow = perturbed_flow(seed=4, scale=0.5)
    u = torch.rand(10, 2, dtype=torch.float64)
    a = flow.log_prob(u, torch.randn(10, CONTEXT, dtype=torch.float64))
    b = flow.log_prob(u, torch.randn(10, CONTEXT, dtype=torch.float64))
    assert (a - b).abs().max() > 1e-2
