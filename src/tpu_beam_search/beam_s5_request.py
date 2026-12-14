"""Lane-zero request agreement across the search mesh."""
from jax import lax
import jax.numpy as jnp


def make_s5_request_call(mesh,*,interpret=False,fields=1):
    """Return the mesh-wide unsigned MAX in lane zero with a neutral tail.

    Every rank participates even on request zero. The same collective runs
    under the compiled and Pallas interpreter callers.
    """
    ranks = mesh.size
    if not isinstance(ranks,int) or not 1 <= ranks <= 128:
        raise ValueError('request rank count must be in [1,128]')
    if type(fields) is not int or not 1 <= fields <= 128:
        raise ValueError('request fields must be in [1,128]')

    def call(request):
        if request.shape != (fields,128) or request.dtype != jnp.uint32:
            raise ValueError(f'request must be uint32 [{fields},128]')
        value = request[0, 0] if fields == 1 else request[:, 0]
        if ranks > 1:
            # Flipping the sign bit preserves uint32 order under signed MAX.
            sign = jnp.uint32(0x80000000)
            signed = lax.bitcast_convert_type(value ^ sign, jnp.int32)
            value = lax.bitcast_convert_type(lax.pmax(signed, 'core'), jnp.uint32) ^ sign
        return jnp.where(jnp.arange(128)[None] == 0,
                         value if fields == 1 else value[:,None],jnp.uint32(0))

    return call
