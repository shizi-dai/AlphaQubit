import stim
import numpy as np


def saveCircuitSvg(circuitPath, svgPath):
    myCircuit = stim.Circuit().from_file(circuitPath)

    svg_content = myCircuit.diagram('timeslice-svg', )  # 生成SVG内容
    with open(svgPath, "w") as svg_file:
        svg_file.write(str(svg_content))

    print(f"SVG file saved to {svgPath}")

def logicalShow(measurements, index):
    '''

    :param measurements: measurement of circuit
    :param index: the index of measurements that need to build logical.
    :return: logits per measurement
    '''
    logicals = []
    for i in range(0, len(measurements)):
        numFalse = 0
        for j in range(0, len(index)):
            # 若第i次测量的第index[j]个值为假
            if not measurements[i][index[j]]:
                numFalse = numFalse + 1
        numFalse = numFalse % 2
        logicals.append(numFalse)
        #print(f'the number of false mod(2): {numFalse}')
    print('logicalShow finesh')
    return logicals



def ifOnlyStablizerToData(measurements, num):
    """

    :param measurements:
    :param num: include the number of stablizer and data qubits.  [stablizer, dataQubit]
    :return:
    """
    rounds = (len(measurements[0])-num[1])/num[0]
    isOnly = True
    for i in range(0, len(measurements)):
        for j in range(0,len(measurements)):

            if np.array_equal(measurements[i][-num[1]:],measurements[j][-num[1]:]):
                if not np.array_equal(measurements[i][0:num[0]],measurements[j][0:num[0]]):
                    print('-------------------------------')
                    print(i)
                    print(measurements[i])
                    print(j)
                    print(measurements[j])
                    print('-----------------------------')
                    isOnly = False
    print('the stablizer to data qubits isOnly:',isOnly)

def measureToDetection(circuit_file, measurements_file, sweep_file, detection_events_output, obs_flips_output):


    # 设置文件路径
    """
    circuit_file = 'circuit_ideal.stim'
    measurements_file = 'measurements.b8'
    sweep_file = 'sweep.b8'
    detection_events_output = 'detection_events.b8'
    obs_flips_output = 'obs_flips_actual.01'
    """

    # 加载文件
    circuit = stim.Circuit.from_file(circuit_file)  # 加载电路文件
    measurements = stim.read_binary_file(measurements_file)  # 加载测量数据
    sweep = stim.read_binary_file(sweep_file)  # 加载sweep配置数据

    # 使用 stim.m2d 执行处理
    detection_events, obs_flips = stim.m2d(
        circuit=circuit,
        measurements=measurements,
        sweep=sweep,
        in_format='b8',
        sweep_format='b8'
    )

    # 保存输出文件
    with open(detection_events_output, 'wb') as f:
        f.write(detection_events)

    with open(obs_flips_output, 'w') as f:
        f.write(obs_flips.decode('utf-8'))  # 将 obs_flips 数据保存为文本文件
