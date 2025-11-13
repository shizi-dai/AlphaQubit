import stim
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

import myCircuitFuction


# 显示SVG图像的函数
def svg_show(svg_path):
    # 使用matplotlib读取并显示SVG图像
    img = mpimg.imread(svg_path)
    plt.imshow(img)
    plt.axis('off')  # 关闭坐标轴显示
    plt.show()

# 生成量子电路
circuit = stim.Circuit().generated(
    'surface_code:rotated_memory_x',  # 表面码
    distance=5,                       # 距离参数
    rounds=5,                         # 测量轮次

)
"""
circuit = stim.Circuit(
    '''
    
    X 0 1
    H 0 1
    TICK
    
    H 0 1
    M 0 1
    TICK
    
    DETECTOR rec[-1] rec[-2]
    OBSERVABLE_INCLUDE(0) rec[-1]
    '''
)
"""
sampler = circuit.compile_sampler()
print(sampler.sample(shots=10))

# 文件路径
circuit_file_path = "surfaceCodeCircuit.stim"

# 保存电路到文件
with open(circuit_file_path, "w") as file:
    file.write(str(circuit))
print(f'circuit was saved to {circuit_file_path}')

# 提取并保存DEM文件
"""dem = circuit.detector_error_model()
dem_file_path = "detector_error_model.dem"
with open(dem_file_path, "w") as dem_file:
    dem_file.write(str(dem))

print(f"DEM file saved to {dem_file_path}")
"""
# 保存SVG电路图
svg_path = "circuit_diagram.svg"
svg_content = circuit.diagram('timeslice-svg',)  # 生成SVG内容
with open(svg_path, "w") as svg_file:
    svg_file.write(str(svg_content))

print(f"SVG file saved to {svg_path}")

# 显示理想电路的测量过程
rootPath = '../../google_qec3v5_experiment_data/'
directoryName = 'surface_code_bZ_d3_r03_center_5_3/'
fileName = 'circuit_ideal.stim'
circuitPath = rootPath+directoryName+fileName

svgPath = 'circuit.svg'
myCircuitFuction.saveCircuitSvg(circuitPath, svgPath)

