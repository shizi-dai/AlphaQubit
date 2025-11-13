import numpy as np
import stim


circuit = stim.Circuit('''
                            R 0 1
                            TICK
                            CX sweep[0] 0
                            TICK
                            M 0 1
                            DETECTOR rec[-2]
                            DETECTOR rec[-1]
                            DETECTOR rec[-1] rec[-2]
                            OBSERVABLE_INCLUDE(0) rec[-2] 
                            OBSERVABLE_INCLUDE(1) rec[-1]
                            OBSERVABLE_INCLUDE(2) rec[-2] rec[-1]
                            ''')
sampler = circuit.compile_sampler()
converter = circuit.compile_m2d_converter()

mesureMents = np.array([[0,0],
                        [1,1],
                        [1,0],
                        [0,1]],dtype=np.bool_)
sweep = np.array([[0],[0],[0],[0]],dtype=np.bool_)
detection,obs = converter.convert(measurements=mesureMents,sweep_bits=sweep,separate_observables=True)

print(f'sampler.sample:\n {sampler.sample(shots=2)}')
print(f'measurements:\n {mesureMents}')
print(f'detection:\n {detection}')
print(f'obs:\n {obs}')
print('int(1.99)', int(1.99999))
print(f'int(np.sqrt(4)): {int(np.sqrt(4))}')


