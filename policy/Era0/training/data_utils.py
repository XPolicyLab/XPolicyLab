import numpy as np

def pad_vector(vector, new_dim):
    """Can be (sequence_length x features_dimension)."""
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    current_dim = shape[-1]
    shape[-1] = new_dim
    new_vector = np.zeros(shape, dtype=vector.dtype)
    new_vector[..., :current_dim] = vector
    return new_vector

def get_history_indices(step_id, history_size, interval):
    return [max(step_id - (history_size - 1 - slot) * interval, 0)
            for slot in range(history_size)]
