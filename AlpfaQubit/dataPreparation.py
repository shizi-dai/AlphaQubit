import torch
import yaml
import stim


def generateStabilizerIndex(batch, measure_qubits, rounds):
    '''
    generate the index of stabilizer corresponding to measurements
    :param batch:
    :param measure_qubits:
    :param rounds:
    :return:
    '''
    index = torch.zeros(size=[measure_qubits * rounds])
    for i in range(0, rounds):
        for j in range(0, measure_qubits):
            index[i * measure_qubits + j] = j
    index = index.unsqueeze(0)
    index = index.repeat([batch,1]).int()     # [batch, measure_qubits * rounds]
    return index

def importData(rootPath, directoryPath):
    # 读取.yml文件
    with open(rootPath + directoryPath + 'properties.yml', 'r') as file:
        data = yaml.safe_load(file)
    # 读取rounds的值
    rounds = data['rounds']
    data_qubits = data['data_qubits']

    num_measurements = data['circuit_measurements']
    num_detectors = data['circuit_detectors']
    num_observables = data['circuit_observables']

    measurements = stim.read_shot_data_file(path=rootPath + directoryPath + 'measurements.b8', format='b8',
                                            num_measurements=num_measurements)
    # print('measurements:',len(measurements),measurements[0])


    detectionEvents = stim.read_shot_data_file(path=rootPath + directoryPath + 'detection_events.b8', format='b8',
                                               num_detectors=num_detectors)
    # print(f'len(detectionEvents): {len(detectionEvents)}, detectionEvents[0][0]: {detectionEvents[0][0]}')

    obs = stim.read_shot_data_file(path=rootPath + directoryPath + 'obs_flips_actual.01', format='01',
                                   num_observables=num_observables)
    # print(f'obs Len: {len(obs)}, obs[0]: {obs[0]}')
    data_yaml = data

    # transform to torch.tensor
    measurements = torch.tensor(measurements).float()
    obs = torch.tensor(obs).float()
    detectionEvents = torch.tensor(detectionEvents).float()

    # print(measurements[0])
    # print(obs)


    return [measurements[:,:num_measurements-data_qubits], detectionEvents, obs, data_yaml]

def dataConcat(measurements, detectionEvents, leakge, leakgeEvents, index):
    '''
    concat the different data as input presentation
    :param measurements:
    :param detectionEvents:
    :param leakge:
    :param leakgeEvents:
    :param index:
    :return:
    '''
    batch = measurements.shape[0]

    data = torch.zeros(size=[batch, measurements.shape[1], 5])

    data[:,:,0] = measurements
    data[:,:,1] = detectionEvents
    data[:,:,2] = leakge
    data[:,:,3] = leakgeEvents
    data[:,:,4] = index

    return data

def dataPreparation(rootPath, directoryPath):
    [measurements, detectionEvents, obs, data_yaml] = importData(rootPath, directoryPath)
    index = generateStabilizerIndex(batch=data_yaml['shots'], measure_qubits=data_yaml['measure_qubits'],
                                    rounds=data_yaml['rounds'])
    leakge = torch.zeros(size=[data_yaml['shots'], data_yaml['measure_qubits'] * data_yaml['rounds']])
    leakgeEvents = torch.zeros(size=[data_yaml['shots'], data_yaml['measure_qubits'] * data_yaml['rounds']])

    data_input = dataConcat(measurements, detectionEvents, leakge, leakgeEvents, index)

    return [data_input, obs]    # [batch, num_measurement, 5], [batch, num_circuit_observables]
                                # num_measurement = rounds * measure_qubits



if __name__ == '__main__':

    batch = 500
    d = 5
    length = d**2 - 1   # the num of stabilizer
    rounds = 15

    measurements = torch.randn(size=[batch, length * rounds])
    detectionEvents = torch.randn(size=[batch, length * rounds])
    leakge = torch.zeros(size=[batch, length * rounds])
    leakgeEvents = torch.zeros(size=[batch, length * rounds])
    index = generateStabilizerIndex(batch, length, rounds)

    data = dataConcat(measurements, detectionEvents, leakge, leakgeEvents, index)

    print(f'index.shape:{index.shape}')
    print(f'data.shape: {data.shape}')


    rootPath = '../../google_qec3v5_experiment_data/'
    directoryName = 'surface_code_bZ_d5_r03_center_5_5/'
    importData(rootPath, directoryName)

    [data_input, obs] = dataPreparation(rootPath, directoryName)

