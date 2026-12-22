// A sliding window (Muse Glimmer): a query sees the last WIN positions up to its own (WIN, a
// specialisation constant the including kernel declares; 0: it sees all of them). A window
// layer's kernels start at the first position of the page (`unit` positions) that holds the
// earliest position the first query of their sub-batch sees, so that each of them covers the
// same positions; GpuModel::eval_batch counts their workgroups the same way (win_lo there).
uint win_lo(uint pf, uint unit) { return WIN == 0u || pf + 1u <= WIN ? 0u : (pf + 1u - WIN) / unit * unit; }
