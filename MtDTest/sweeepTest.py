import numpy as np
import stim
import numpy as np

sweep = np.array([[1],[0]])
circuit = stim.Circuit('''
                            R 0 1
                            CX sweep[0] 0
                            TICK
                            M 0 1''')

sampler = circuit.compile_sampler()

measurements = sampler.sample(shots=2)
print(f'measurements:\n {measurements}')