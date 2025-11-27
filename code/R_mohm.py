import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import zscore
import warnings
warnings.filterwarnings('ignore')


class BatteryResistanceCalculator:
    """
    电池单体欧姆内阻计算类
    """
    
    def __init__(self, input_path, output_path, window_size=100):
        """
        初始化参数
        :param input_path: 输入数据文件路径
        :param output_path: 输出结果文件路径
        :param window_size: 滑动窗口大小
        """
        self.input_path = input_path
        self.output_path = output_path
        self.window_size = window_size
        self.raw_df = None          # 原始数据
        self.filtered_df = None     # 筛选后的数据
        self.ratio_low = None       # 低频内阻数据
        self.num_cells = 0          # 单体电池数量
    
    def load_data(self):
        """加载并预处理原始数据"""
        try:
            # 读取数据
            self.raw_df = pd.read_csv(self.input_path)
            print(f"成功加载数据，原始数据形状：{self.raw_df.shape}")
            
            # 选择需要的列
            cols_needed = ['server_time', 'tc', 'soc', 'min_volt', 'uptime', 'voltage']
            self.raw_df = self.raw_df[cols_needed]
            
            # 筛选高频采集数据
            self.raw_df = self.raw_df[self.raw_df['tc'] > 0]
            self.raw_df = self.raw_df[self.raw_df['min_volt'].isna()]
            
            print(f"数据筛选完成，筛选后形状：{self.raw_df.shape}")
            return True
            
        except FileNotFoundError:
            print(f"错误：找不到文件 {self.input_path}")
            return False
        except KeyError as e:
            print(f"错误：数据中缺少必要的列 {e}")
            return False
        except Exception as e:
            print(f"数据加载失败：{str(e)}")
            return False
    
    def calculate_differences(self):
        """计算电流和电压的一阶差分"""
        try:
            # 计算电流一阶差分
            self.raw_df['tc_diff'] = self.raw_df['tc'].diff()
            
            # 解析电压列表并计算电压差分
            self.raw_df['voltage_list'] = self.raw_df['voltage'].apply(eval)
            voltage_array = np.array(self.raw_df['voltage_list'].tolist())
            voltage_diff_array = np.diff(voltage_array, axis=0, prepend=np.nan)
            self.raw_df['voltage_diff'] = [list(row) for row in voltage_diff_array]
            
            # 记录单体数量
            self.num_cells = voltage_array.shape[1]
            print(f"检测到单体电池数量：{self.num_cells}")
            
            return True
            
        except Exception as e:
            print(f"差分计算失败：{str(e)}")
            return False
    
    def filter_effective_data(self):
        """筛选电流有效爬升阶段的数据"""
        try:
            # 筛选条件：电流差分>0.8 且 所有电压差分>=0
            condition_tc = self.raw_df['tc_diff'] > 0.8
            condition_voltage = self.raw_df['voltage_diff'].apply(
                lambda x: all(v >= 0 for v in x) if isinstance(x, list) else False
            )
            
            self.filtered_df = self.raw_df[condition_tc & condition_voltage].copy()
            print(f"有效数据筛选完成，有效数据条数：{len(self.filtered_df)}")
            
            if len(self.filtered_df) == 0:
                print("警告：未筛选出任何有效数据")
                return False
            
            return True
            
        except Exception as e:
            print(f"数据筛选失败：{str(e)}")
            return False
    
    def extract_low_freq(self, signal):
        """
        处理逻辑：每个窗口去除最小10个和最大10个值，剩余数据计算上四分位数（3/4分位数）
        :param signal: 输入信号数组
        :return: 处理后的低频信号数组
        """
        n = len(signal)
        low_freq = np.full(n, np.nan)  # 初始化为NaN
        
        # 滑动窗口处理
        for i in range(self.window_size - 1, n):
            # 截取当前窗口
            window = signal[i - self.window_size + 1:i + 1]
            
            # 去极值处理
            if len(window) >= 100:  # 确保至少能去除5个最小值和5个最大值
                sorted_window = np.sort(window)
                trimmed_window = sorted_window[10:-10]  # 去除极值
                if len(trimmed_window) > 0:
                    low_freq[i] = np.quantile(trimmed_window, 0.75)
            else:
                print(f"窗口{i-self.window_size+1}到{i}：无法去极值（窗口大小{len(window)}）")
        
        return low_freq
    
    def calculate_resistance(self):
        """计算单体电池内阻并提取低频成分"""
        try:
            # 提取电压和电流差分数据
            V_cells = np.array(self.filtered_df['voltage_list'].tolist())
            tc_diff = self.filtered_df['tc_diff'].values
            voltage_diff = np.array(self.filtered_df['voltage_diff'].tolist())
            
            # 计算原始内阻比值 (电压差分/1000 转换单位，电流差分扩展维度)
            ratio = (voltage_diff / 1000) / tc_diff[:, np.newaxis] * 1000
            
            # 对每个单体进行滑动窗口处理
            self.ratio_low = np.array([
                self.extract_low_freq(ratio[:, i]) 
                for i in range(self.num_cells)
            ]).T  # 形状：(n, num_cells)
            
            print(f"内阻计算完成，数组形状：{self.ratio_low.shape}")
            return True
            
        except Exception as e:
            print(f"内阻计算失败：{str(e)}")
            return False
    
    def save_results(self):
        """保存结果到CSV文件"""
        try:
            # 构建保存数据
            data_to_save = {'server_time': self.filtered_df['server_time'].values}
            for i in range(self.num_cells):
                data_to_save[f'R_{i+1}'] = self.ratio_low[:, i]
            
            # 创建DataFrame并保存
            df_save = pd.DataFrame(data_to_save)
            df_save.to_csv(self.output_path, index=False)
            
            print(f"结果已保存至：{self.output_path}")
            print(f"保存数据形状：{df_save.shape}")
            
            return True
            
        except Exception as e:
            print(f"结果保存失败：{str(e)}")
            return False
    
    def run(self):
        """
        执行完整的计算流程
        :return: 成功返回True，失败返回False
        """
        print("="*50)
        print("开始电池内阻计算流程")
        print("="*50)
        
        # 执行完整流程
        steps = [
            ("加载数据", self.load_data),
            ("计算差分", self.calculate_differences),
            ("筛选有效数据", self.filter_effective_data),
            ("计算内阻", self.calculate_resistance),
            ("保存结果", self.save_results)
        ]
        
        for step_name, step_func in steps:
            print(f"\n正在执行：{step_name}")
            if not step_func():
                print(f"流程终止：{step_name} 失败")
                return False
        
        print("\n" + "="*50)
        print("所有流程执行完成！")
        print("="*50)
        return True



def main():
    """主函数"""
    # 配置参数
    INPUT_PATH = "/home/cph/udan/IC/data/FFFFFFFF463646530838304C35002E00_union.csv"
    OUTPUT_PATH = "/home/cph/udan/IC/result/R.csv"
    WINDOW_SIZE = 100
    
    # 创建计算实例
    calculator = BatteryResistanceCalculator(
        input_path=INPUT_PATH,
        output_path=OUTPUT_PATH,
        window_size=WINDOW_SIZE
    )
    
    # 执行计算
    calculator.run()


# 调用示例
if __name__ == "__main__":

    main()
    