import numpy as np

# 本文件只存放静态数据集元信息，不包含数据读取和训练逻辑。
# 数据路径字典：corrected 表示校正后的高光谱图像，gt 表示类别标签。

dataset_path = {

    'PU': {'corrected': '/data/zsr/code/dataset/PaviaU/paviaU.mat',
           'gt': '/data/zsr/code/dataset/PaviaU/paviaU_gt.mat'},

    'IP': {'corrected': '/data/zsr/code/dataset/IndianPines/Indian_pines_corrected.mat',
           'gt': '/data/zsr/code/dataset/IndianPines/Indian_pines_gt.mat'},

    'Salinas': {'raw': '/data/zsr/code/dataset/Salinas/Salinas.mat',
                'corrected': '/data/zsr/code/dataset/Salinas/Salinas_corrected.mat',
                'gt': '/data/zsr/code/dataset/Salinas/Salinas_gt.mat'},

    'KSC': {'corrected': '/data/zsr/code/dataset/KSC/KSC.mat',
            'gt': '/data/zsr/code/dataset/KSC/KSC_gt.mat'},

    'Botswana': {'corrected': '/data/zsr/code/dataset/Botswana/Botswana.mat',
                 'gt': '/data/zsr/code/dataset/Botswana/Botswana_gt.mat'},

    'ZY_HHK': {'corrected': '/data/zsr/code/dataset/ZY_HHK/ZY_hhk.mat',
               'gt': '/data/zsr/code/dataset/ZY_HHK/ZY_hhk_gt.mat'},

    'Houston': {'corrected': '/data/zsr/code/dataset/HoustonU/Houston.mat',
                'gt': '/data/zsr/code/dataset/HoustonU/Houston_gt.mat'},

    'LongKou': {'corrected': '/data/zsr/code/dataset/LongKou/WHU_Hi_LongKou.mat',
                'gt': '/data/zsr/code/dataset/LongKou/WHU_Hi_LongKou_gt.mat'},

    'GF_HHK': {'corrected': '/data/zsr/code/dataset/GF_HHK/huanghekou_data.mat',
               'gt': '/data/zsr/code/dataset/GF_HHK/huanghekou_gt.mat'},

    'CHI': {'corrected': '/data/zsr/code/dataset/Chikusei/Chikusei.mat',
            'gt': '/data/zsr/code/dataset/Chikusei/Chikusei_gt.mat'},

    'PaviaC': {'corrected': '/data/zsr/code/dataset/PaviaC/pavia.mat',
               'gt': '/data/zsr/code/dataset/PaviaC/pavia_gt.mat'},
    'Houston18': {'corrected': '/data/zsr/dataset/os/Houston/Houston18.mat',
                  'gt': '/data/zsr/dataset/os/Houston/Houston18_gt.mat'},

}

# 数据集简称到论文/文件常用名称的映射。
dataset_name_dict = {
    'PU': 'PaviaU',
    'PC': 'Pavia',
    'IP': 'Indian_pines',
    'Salinas': 'Salinas',
    'KSC': 'KSC',
    'Botswana': 'Botswana',
    'HHK': 'HuangHeKou',
    'Houston': 'Houston_University',
    'CHI': 'Chikusei',
    'PaviaC': 'PaviaC',
    'Houston18': 'Houston18',
}

# 数据集空间尺寸与原始光谱波段数，格式为 [行, 列, 波段数]。
dataset_size_dict = {
    'PU': [610, 340, 103],
    'IP': [145, 145, 200],
    'Salinas': [512, 217, 204],
    'KSC': [512, 614, 176],
    'Botswana': [1476, 256, 145],
    'ZY_HHK': [1147, 1600, 119],
    'Houston': [349, 1905, 144],
    'LongKou': [550, 400, 270],
    'GF_HHK': [1342, 1185, 285],
    'CHI': [2517, 2335, 128],
    'PaviaC': [1096, 715, 102],
    'Houston18': [210, 954, 48],
}

# 各数据集的类别名称，顺序必须与标签值 1..C 一一对应。
dataset_class_dict = {

    'PU': ["Asphalt", "Meadows", "Gravel", "Trees",
           "Painted metal sheets", "Bare Soil", "Bitumen",
           "Self-Blocking Bricks", "Shadows"],

    'IP': ["Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture", "Grass-trees",
           "Grass-pasture-mowed", "Hay-windrowed", "Oats", "Soybean-notill", "Soybean-mintill",
           "Soybean-clean", "Wheat", "Woods", "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers"],

    'Salinas': ["Brocoli_green_weeds_1", "Brocoli_green_weeds_2", "Fallow", "Fallow_rough_plow",
                "Fallow_smooth", "Stubble", "Celery", "Grapes_untrained", "Soil_vinyard_develop",
                "Corn_senesced_green_weeds", "Lettuce_romaine_4wk", "Lettuce_romaine_5wk",
                "Lettuce_romaine_6wk", "Lettuce_romaine_7wk", "Vinyard_untrained", "Vinyard_vertical_trellis"],

    'KSC': ["Scrub", "Willow swamp", "Cabbage palm hammock", "Cabbage palm/oak hammock",
            "Slash pine", "Oak/broadleaf hammock", "Hardwood swamp", "Graminoid marsh",
            "Spartina marsh", "Cattail marsh", "Salt marsh", "Mud flats", "Wate"],

    'Botswana': ["Water", "Hippo grass", "Floodplain grasses 1", "Floodplain grasses 2", "Reeds", "Riparian",
                 "Firescar", "Island interior", "Acacia woodlands", "Acacia shrublands", "Acacia grasslands",
                 "Short mopane", "Mixed mopane", "Exposed soils"],

    'ZY_HHK': ["Reed", "Spartina alterniflora", "Salt filter pond", "Salt evaporation pond", "Dry pond", "Tamarisk",
               "Salt pan", "Seepweed", "River", "Sea", "Mudbank", "Tidal creek", "Fallow land",
               "Ecological restoration pond", "Robinia", "Fishpond", "Pit pond", "Building", "Bare land", "Paddyfield",
               "Cotton", "Soybean", "Corn"],

    'Houston': ["Healthy grass", "Stressed grass", "Synthetic grass", "Trees", "Soil", "Water", "Residential",
                "Commercial", "Road", "Highway", "Railway", "Parking Lot1", "Parking Lot2", "Tennis court",
                "Running track"],

    'LongKou': ["Corn", "Cotton", "Sesame", "Broad-leaf soybean", "Narrow-leaf soybean",
                "Rice", "Water", "Roads and houses", "Mixed weed"],

    'GF_HHK': ["Aquaculture", "Seep sea", "Soybean", "Rice", "Building", "Maize", "Broomcorn",
               "Locust", "Spartina", "Shallow sea", "Mud flat", "River", "Suaeda salsa", "Reed",
               "Salt marsh", "Intertidal saltwater", "Tamarix", "Pond", "Flood plain",
               "Freshwater herbaceous marsh", "Aquatic vegetation"],
    'CHI': [
        "Water", "Bare soil (school)", "Bare soil (park)", "Bare soil (farmland)",
        "Natural plants", "Weeds in farmland", "Forest", "Grass",
        "Rice filed (grown)", "Rice filed (first stage)", "Row crops",
        "Plastic house", "Mammade (non-dark)", "Mammade (dark)", "Mammade (blue)",
        "Mammade (red)", "Mammade grass", "Asphalt"
    ],
    'Houston18': [
        "Healthy grass", "Stressed grass", "Artificial turf", "Evergreen trees", "Deciduous trees", "Bare earth",
        "Water", "Residential buildings", "Non-residential buildings", "Roads", "Sidewalks", "Crosswalks",
        "Major thoroughfares", "Highways", "Railways", "Paved parking lots", "Unpaved parking lots", "Cars",
        "Trains", "Stadium seats"
    ]

}

# 分类图可视化使用的 RGB 调色板。
color_map_dict = {

    'PU': np.array([
        [0, 255, 255],  # Asphalt - 青色（沥青）1
        [0, 255, 0],  # Meadows - 亮绿（草地）1
        [255, 105, 180],  # Gravel - 粉红（砾石）
        [255, 0, 0],  # Trees - 纯红（树木）1
        [255, 0, 255],  # Painted metal sheets - 黄色（涂漆金属板）
        [255, 255, 255],  # Bare Soil - 橙色（裸土）1
        [255, 105, 0],  # Bitumen - 春绿色（沥青）1
        [148, 0, 211],  # Self-Blocking Bricks - 紫色（自锁砖）1
        [255, 255, 0]  # Shadows - 白色（阴影）1
    ], dtype=np.uint8),

    'IP': np.array([[0, 255, 255],  # 0: 亮青 (纯青色，极为显眼)
                    [128, 0, 128],  # 1: 深紫 (高对比度暗色)
                    [120, 120, 120],  # 2: 中灰 (保留你设定的灰度)
                    [173, 255, 47],  # 3: 荧光黄绿 (极其鲜亮的浅绿，与深绿区分)
                    [255, 0, 0],  # 4: 纯红 (最高警示色)
                    [255, 255, 255],  # 5: 纯白 (你要求的白色)
                    [128, 128, 0],  # 6: 橄榄暗黄 (压暗的黄色，与纯黄完美错开)
                    [139, 69, 19],  # 7: 棕褐色 (经典土壤色，对比度强)
                    [255, 182, 193],  # 8: 浅粉 (极其柔和的亮色，与纯红/品红分离)
                    [255, 0, 255],  # 9: 品红 (亮紫色，与深紫形成明暗对比)
                    [0, 0, 255],  # 10: 纯蓝 (深邃冷色)
                    [0, 128, 128],  # 11: 墨绿/深青 (与 0 的亮青色形成强烈明暗差)
                    [135, 206, 235],  # 12: 天空蓝 (极浅的蓝，与纯蓝完全分离)
                    [0, 255, 0],  # 13: 纯绿 (正绿色)
                    [255, 255, 0],  # 14: 纯黄 (最亮暖色)
                    [255, 128, 0]  # 15: 亮橙色 (填补红黄之间的色相)
                    ], dtype=np.uint8),

    'Salinas': np.array([[0, 168, 132], [76, 0, 115], [0, 255, 255], [190, 255, 232], [255, 255, 0],
                         [115, 0, 0], [205, 205, 102], [255, 255, 255], [215, 158, 158], [255, 115, 223],
                         [0, 0, 255], [156, 156, 156], [115, 223, 255], [0, 255, 0], [255, 0, 0],
                         [255, 170, 0]], dtype=np.uint8),

    'KSC': np.array([[0, 168, 132], [76, 0, 115], [255, 0, 0], [190, 255, 232], [0, 0, 0],
                     [115, 0, 0], [205, 205, 102], [137, 90, 68], [215, 158, 158], [255, 115, 223],
                     [0, 0, 255], [156, 156, 156], [115, 223, 255]], dtype=np.uint8),

    'Botswana': np.array([[0, 168, 132], [76, 0, 115], [0, 0, 0], [190, 255, 232], [255, 0, 0],
                          [115, 0, 0], [205, 205, 102], [137, 90, 68], [215, 158, 158], [255, 115, 223],
                          [0, 0, 255], [156, 156, 156], [115, 223, 255], [0, 255, 0]], dtype=np.uint8),

    'Houston': np.array([[0, 255, 0],  # Healthy grass - 亮绿（健康草地）
                         [255, 0, 255],  # Stressed grass - 品红（压力草地）
                         [0, 128, 128],  # Synthetic grass - 蓝绿（人造草地）
                         [34, 139, 34],  # Trees - 森林绿（树木）
                         [139, 69, 19],  # Soil - 棕色（土壤）
                         [0, 0, 255],  # Water - 纯蓝（水体）
                         [255, 0, 0],  # Residential - 纯红（住宅区）
                         [255, 165, 0],  # Commercial - 橙色（商业区）
                         [128, 128, 128],  # Road - 灰色（道路）
                         [255, 255, 0],  # Highway - 黄色（高速公路）
                         [128, 0, 128],  # Railway - 紫色（铁路）
                         [192, 192, 192],  # Parking Lot1 - 银灰（停车场1）
                         [0, 255, 255],  # Parking Lot2 - 青色（停车场2）
                         [255, 192, 203],  # Tennis court - 粉红（网球场）
                         [255, 215, 0]  # Running track - 金色（跑道）
                         ], dtype=np.uint8),

    'LongKou': np.array([[255, 0, 0], [240, 155, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255], [0, 138, 138],
                         [0, 0, 255], [0, 0, 0], [160, 32, 240]], dtype=np.uint8),

    'GF_HHK': np.array([[128, 255, 0], [0, 30, 190], [218, 112, 213], [0, 138, 140], [255, 128, 80], [255, 255, 0],
                        [47, 139, 88], [0, 255, 0], [255, 165, 0], [128, 255, 212], [204, 0, 0], [140, 0, 0],
                        [0, 0, 140], [254, 0, 0], [218, 112, 213], [65, 105, 226], [0, 140, 0], [255, 0, 255],
                        [245, 164, 98], [0, 255, 255], [0, 0, 254]], dtype=np.uint8),
    'CHI': np.array([
        [0, 0, 255],  # Water - 纯蓝（水体）
        [255, 215, 0],  # Bare soil (school) - 亮金色（裸土-学校）
        [139, 69, 19],  # Bare soil (park) - 深棕色（裸土-公园）
        [205, 133, 63],  # Bare soil (farmland) - 浅棕色（裸土-农田）
        [0, 255, 0],  # Natural plants - 亮绿（自然植被）
        [255, 255, 0],  # Weeds in farmland - 明黄（农田杂草）
        [0, 100, 0],  # Forest - 深绿（森林）
        [50, 205, 50],  # Grass - 草绿（草地）
        [0, 128, 128],  # Rice filed (grown) - 蓝绿色（成熟稻田）
        [255, 165, 0],  # Rice filed (first stage) - 橙黄（初期稻田）
        [128, 0, 128],  # Row crops - 紫色（行播作物）
        [255, 0, 255],  # Plastic house - 品红（塑料大棚）
        [192, 192, 192],  # Mammade (non-dark) - 银灰（非暗人造）
        [64, 64, 64],  # Mammade (dark) - 深灰（暗人造）
        [0, 0, 128],  # Mammade (blue) - 深蓝（蓝色人造）
        [255, 0, 0],  # Mammade (red) - 纯红（红色人造）
        [144, 238, 144],  # Mammade grass - 浅绿（人造草地）
        [128, 128, 0]  # Asphalt - 橄榄灰（沥青道路）
    ], dtype=np.uint8),
    'Houston18': np.array([
        [0, 255, 0],  # Healthy grass - 亮绿
        [255, 0, 255],  # Stressed grass - 品红
        [0, 0, 255],  # Artificial turf - 蓝绿
        [255, 255, 0],  # Evergreen trees - 森林绿
        [0, 100, 0],  # Deciduous trees - 深绿
        [255, 0, 0],  # Bare earth - 棕色
        [0, 0, 255],  # Water - 蓝色
        [255, 255, 255],  # Stadium seats - 粉色,  # Unpaved parking lots - 深灰
        [255, 255, 255],  # Stadium seats - 粉色,  # Cars - 青色
        [255, 255, 255],  # Stadium seats - 粉色
        [255, 255, 255],  # Stadium seats - 粉色
        [255, 255, 255],  # Stadium seats - 粉色,
        [255, 255, 255],  # Stadium seats - 粉色,  # Unpaved parking lots - 深灰
        [255, 255, 255],  # Stadium seats - 粉色,  # Cars - 青色
        [255, 255, 255],  # Stadium seats - 粉色
        [255, 255, 255],  # Stadium seats - 粉色
        [255, 255, 255],  # Stadium seats - 粉色,  # Unpaved parking lots - 深灰
        [255, 255, 255],  # Stadium seats - 粉色,  # Cars - 青色
        [255, 255, 255],  # Stadium seats - 粉色
        [255, 255, 255],  # Stadium seats - 粉色
    ], dtype=np.uint8)
}

# 伪彩色图像使用的光谱波段组合。
false_color_dict = {
    'PU': [102, 56, 31],
    'IP': [50, 27, 17],
    'Salinas': [57, 27, 17],
    'KSC': [],
    'Botswana': [],
    'Houston': [80, 59, 40],
    'LongKou': [180, 126, 72],
    'CHI': [80, 40, 20],  # 示例伪彩色通道组合
    'PaviaC': [1, 55, 31],
    'Houston18': [35, 20, 10],
}

# 真彩色图像使用的光谱波段组合。
true_color_dict = {
    'PU': [56, 31, 6],
    'IP': [27, 17, 7],
    'Salinas': [27, 17, 7],
    'KSC': [],
    'Botswana': [],
    'CHI': [27, 100, 100],
    'PaviaC': [56, 31, 6],
    'Houston18': [20, 12, 5],
}
