import stim

from stimTest import myCircuitFuction

rootPath = '../../google_qec3v5_experiment_data/'
directoryName = 'surface_code_bZ_d5_r15_center_5_5/'
measurementFileName = 'measurements.b8'
detectionFileName = 'detection_events.b8'
ObsFileName = 'obs_flips_actual.01'
sweepFileName = 'sweep.b8'
circuitFileName = 'circuit_ideal.stim'

measurements = stim.read_shot_data_file(path=rootPath + directoryName + measurementFileName, format='b8', num_measurements=385)
print(len(measurements))

detectionEvents = stim.read_shot_data_file(path=rootPath+directoryName+detectionFileName, format='b8', num_detectors=360)
print(f'len(detectionEvents): {len(detectionEvents)}, detectionEvents[0][0]: {detectionEvents[0][0]}')

obs = stim.read_shot_data_file(path=rootPath+directoryName+ObsFileName,format='01',num_observables=1)
print(f'obs Len: {len(obs)}, obs[0]: {obs[0]}')

sweep = stim.read_shot_data_file(path=rootPath + directoryName + sweepFileName, format='b8', num_measurements=25)
print(f"sweep len:{len(sweep)},\n sweep[0]: {sweep[0]}")

logicals = myCircuitFuction.logicalShow(measurements, [-15, -19, -22, -24, -25])

circuit = stim.Circuit().from_file(rootPath+directoryName+circuitFileName)

sampler = circuit.compile_sampler()
sampleMeasurements=sampler.sample(shots=20)
sampleLogits = myCircuitFuction.logicalShow(sampleMeasurements, [-15, -19, -22, -24, -25])

for i in range(0,20):
    print(i)
    print(f'obs: {obs[i]}')
    print(f'logicals:{logicals[i]}')
    print(f'sampleLogits: {sampleLogits[i]}')
