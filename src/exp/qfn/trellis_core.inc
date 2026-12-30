/* Part of src/p36.c, only with make P36_EXPERIMENTAL_POOL=1: the check of a file with trellis weights (p36_trellis.h). */

/* The number of state bits is a key of the file. The same types with another number would decode to noise without an error. */
static void p36x_trellis_check(const p36_model *m) {
    uint32_t bits = 0;
    bool trellis = false;
    for (uint64_t i = 0; i < m->n_tensors; i++)
        trellis = trellis || m->tensors[i].type == P36X_TENSOR_TQK6 || m->tensors[i].type == P36X_TENSOR_TQK7;
    if (!trellis || (model_get_u32(m, "agention.trellis.state_bits", &bits) && bits == P36X_TQ_STATE_BITS)) return;
    fprintf(stderr, "p36: agention.trellis.state_bits is %s, only %d is supported\n", bits ? "another number" : "missing", P36X_TQ_STATE_BITS);
    exit(1);
}
