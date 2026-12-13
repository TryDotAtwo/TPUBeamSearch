"""Run the production CLI with the default schedule."""
import runpy

runpy.run_module('tpu_beam_search.cli', run_name='__main__')
