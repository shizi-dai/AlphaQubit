import stim


rootPath = '../google_qec3v5_experiment_data/'
directoryName = 'repetition_code_bZ_d25_r50_center_5_5/'
fileName = 'measurements.b8'
with open(rootPath+directoryName+fileName,'rb') as f:
    print(' '.join(hex(e)[2:] for e in f.read()))