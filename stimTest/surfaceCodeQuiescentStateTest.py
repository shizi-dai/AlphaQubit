import stim

from stimTest import myCircuitFuction

surfaceCodeFilePath = 'surfaceCodeCircuit.stim'
surfaceCode = stim.Circuit().from_file(surfaceCodeFilePath)

sampler = surfaceCode.compile_sampler()
myCircuitFuction.logicalShow(sampler.sample(shots=100), [-5, -10, -15, -20, -25])
myCircuitFuction.ifOnlyStablizerToData(sampler.sample(shots=100), [24, 25])
print(sampler.sample(shots=10)[1])