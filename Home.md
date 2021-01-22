# 학생을 위한 카풀 형태의 셔틀버스 시스템

## 목차

1. 개요

2. 분석 준비

3. 분석 - 가설 1 검증; 10대 학생의 교통이용 패턴이 다른 연령대의 집단과 시간적 동선이 많이 겹친다

4. 분석 - 가설 2 검증; 10대 학생의 코로나 확진의 주 원인은 타인으로부터의 감염이고, 최초 감염자인 10대는 타 연령대에 비해 클러스터의 규모가 작다

5. 정책 제안 및 기대효과

***

## 개요

코로나19로 인해 2020년에는 최대 40% 정도의 지하철 및 버스의 사용량이 감소하였다.

버스 및 지하철의 사용량은 지하철과 버스가 감염의 주요 경로가 될 수 있기 때문에 감소한 것으로 추정된다.

물론 서울시의 사례( http://mediahub.seoul.go.kr/archives/1284399 )로 볼 때 버스와 지하철은 코로나에 상대적으로 안전한 것으로 확인된다.

하지만 최근의 뉴스( https://newsis.com/view/?id=NISX20200826_0001143772&cID=10201&pID=10200 )에 따르면, 지하철 및 버스 내에서 마스크를 쓰지 않는 사람들이 존재한다.

또한 데이터에 따르면 버스와 지하철의 사용량은 생각보다 빠른 속도로 회복되고 있음을 알 수 있었다.

이러한 결과로 인해 버스와 지하철이 새로운 감염원이 될 확률은 점점 증가하고 있다.

이에 따라 본 프로젝트에서는 10대 학생의 대중교통 이용 패턴과 연령대에 따라서 코로나 확진자 수의 발생 패턴에 대해 알아보고자 우리는 총 2가지 가설을 검증하고자 한다.

가설 1 : 10대 학생의 교통이용 패턴이 다른 연령대의 집단과 시간적 동선이 많이 겹친다.
가설 2 : 10대 학생의 코로나 확진의 주 원인은 타인으로부터의 감염이고, 최초 감염자인 10대는 타 연령대에 비해 클러스터의 규모가 작다.
이러한 가설의 검증을 바탕으로 우리는 10대 학생(초, 중, 고)을 대상으로 학교를 오고 갈 때, 학생들만을 대상으로 한 카풀형태의 셔틀버스 시스템을 제안하고자 한다.

그리고 해당 시스템이 적용된 예시로 서울시 내 예상경로를 만들 예정이다.

***

## 분석 준비

### 라이브러리

본 프로젝트에서는 분석을 위해 다음과 같은 라이브러리를 사용하였다.

* cudf
* dask
* pandas
* numpy
* sklearn
* seaborn
* matplotlib

특히, cudf와 dask같은 경우는 각각 gpu와 multiprocess를 pandas에 적용시킨 라이브러리로 기존의 pandas를 이용하는 것 보다 훨씬 효율적인 데이터처리를 가능하게 해주었다.

<pre>
<code>
import dask_cudf
from dask_cuda import LocalCUDACluster
from dask.distributed import Client

cluster = LocalCUDACluster(local_directory="/tmp/kkong_don")
client = Client(cluster)

import cudf
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import umap

import seaborn as sns

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager as fm
mpl.rcParams['axes.unicode_minus'] = False
plt.rc('font', family="NanumBarunGothic", size=15)
import calmap
import squarify

from collections import Counter

from tqdm.notebook import tqdm
</code>
</pre>


<pre>
<code>
/opt/miniconda3/envs/BigData/lib/python3.6/site-packages/distributed/node.py:155: UserWarning: Port 8787 is already in use.
Perhaps you already have a cluster running?
Hosting the HTTP server on port 40261 instead
  http_address["port"], self.http_server.port
</code>
</pre>

### 데이터 처리를 위한 함수

아래의 helper들은 데이터 처리를 위해 만들어졌다.

아래 제시될 결과에 따르면 주말과 주중의 이용양상이 다름을 알 수 있었다.

이를 해결하기 위해선 2019년과 2020년에서 요일을 맞추어줄 필요가 있었다.

이를 위해 아래 helper들이 만들어졌다.

to_week_array는 1월 1일부터 시작되는 데이터가 존재할 때, 이를 각 행은 한 주, 각 열은 요일을 뜻하는 배열로 형태를 바꾸어 준다.

mask_and_sum은 일별 데이터를 통계를 내어 주별 데이터로 바꾸어 준다. 이때, 인풋으로 들어온 두 배열 각각 값을 가지는 부분만 가져와서 마스킹 후 계산한다.

<pre>
<code>
def to_week_array(*args, offset=0):
    if len(args)==0:
        raise TypeError("Function takes at least 1 positional arguments (0 given)")
    num_weeks = (len(args[0])+offset-1)//7 + 1
    ans = []
    len_arr_in_args = len(args[0])
    for arr in args:
        if len(arr)!=len_arr_in_args:
            raise TypeError("Not all of positional arguments are same length")
        arr1 = np.zeros((num_weeks * 7), dtype=np.int64)
        arr1[offset:offset+len(arr)] = arr
        arr1 = arr1.reshape((num_weeks,7))
        ans.append(arr1)
    if len(ans)==1:
        return ans[0]
    else:
        return tuple(ans)
</code>
</pre>

<pre>
<code>
def mask_and_sum(_np1, _np2):
    if _np1.shape[0]!=_np2.shape[0]:
        min_num = min(_np1.shape[0], _np2.shape[0])
        np1, np2 = _np1[:min_num, :], _np2[:min_num, :]
    else:
        np1, np2 = _np1, _np2
    mask1 = np1 !=0
    mask2 = np2 !=0

    mask = np.logical_and(mask1, mask2)
    div = np.sum(mask, axis=1)
    arr1 = np.sum(np1*mask, axis=1)
    arr2 = np.sum(np2*mask, axis=1)
    
    return arr1/div, arr2/div
</code>
</pre>

모든 주 단위 데이터는 크기가 (22, 7)인 행렬로 처리될 예정이다. 첫 번째 차원은 각 주에 대한 행이고, 열은 요일을 의미한다.

### 교통카드 사용 데이터

우리는 가설 1의 분석을 위해서 교통카드 사용 데이터를 이용하였다. 이를 위해서 다음과 같이 데이터를 불러오고, 2019년과 2020년 사이에 있는 주일의 주기를 맞추었다.


<pre>
<code>
DM_PUBTRF_USESTF_T_column_names = ["년도", "년월", "운행 일자", "요일 구분", "이용자 유형 코드", "정산사 ID", "정산 지역 코드",\
                                   "교통수단 구분 코드", "노선 ID", "정류장 ID", "시도 코드", "시군구 코드", "이용 지역 코드", "이용 인원"]
DM_PUBTRF_USESTF_T = dask_cudf.read_csv("data/CARD/DM_PUBTRF_USESTF_T.dat", sep="|", header=None, names=DM_PUBTRF_USESTF_T_column_names).repartition(npartitions=100)
data_with_trans_type_and_region = DM_PUBTRF_USESTF_T[["운행 일자", "교통수단 구분 코드", "이용 인원", "시도 코드"]].groupby(["운행 일자", "교통수단 구분 코드", "시도 코드"]).sum().compute()
data_with_trans_type_and_region.reset_index(inplace=True)
data_with_trans_type_and_region
</code>
</pre>

<pre>
<code>
/opt/miniconda3/envs/BigData/lib/python3.6/site-packages/fsspec/implementations/local.py:33: FutureWarning: The default value of auto_mkdir=True has been deprecated and will be changed to auto_mkdir=False by default in a future release.
  FutureWarning,
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105437067-b9b4f180-5ca3-11eb-9491-7318f0458b9a.png)

<pre>
<code>
Total_data = data_with_trans_type_and_region[["운행 일자", "이용 인원"]].groupby("운행 일자").sum().sort_index()
Bus_data = data_with_trans_type_and_region.loc[data_with_trans_type_and_region["교통수단 구분 코드"]=="B", ["운행 일자", "이용 인원"]].groupby("운행 일자").sum().sort_index()
Metro_data = data_with_trans_type_and_region.loc[data_with_trans_type_and_region["교통수단 구분 코드"]=="T", ["운행 일자", "이용 인원"]].groupby("운행 일자").sum().sort_index()

offset_2019 = 1 # 2019년은 1월1일이 화요일임
offset_2020 = 2 # 2020년은 1월1일이 수요일임

# 1st axis: 주, 2nd axis: 요일(월, 화, 수, 목, 금, 토, 일), 3rd axis: 총합, 버스, 지하철
data_card_2019 = np.zeros((22*7, 3), dtype=np.int64)
# 1st axis: 주, 2nd axis: 요일(월, 화, 수, 목, 금, 토, 일), 3rd axis: 총합, 버스, 지하철
data_card_2020 = np.zeros((22*7, 3), dtype=np.int64) 
</code>
</pre>

<pre>
<code>
tot_array_2019 = Total_data.iloc[:151, :].as_matrix()[:, 0]
bus_array_2019 = Bus_data.iloc[:151, :].as_matrix()[:, 0]
met_array_2019 = Metro_data.iloc[:151, :].as_matrix()[:, 0]

tot_array_2019, bus_array_2019, met_array_2019 = to_week_array(tot_array_2019, bus_array_2019, met_array_2019, offset=offset_2019)

tot_array_2020 = Total_data.iloc[151:, :].as_matrix()[:, 0]
bus_array_2020 = Bus_data.iloc[151:, :].as_matrix()[:, 0]
met_array_2020 = Metro_data.iloc[151:, :].as_matrix()[:, 0]

tot_array_2020, bus_array_2020, met_array_2020 = to_week_array(tot_array_2020, bus_array_2020, met_array_2020, offset=offset_2020)
</code>
</pre>

### 정류장별 이용량 데이터

또한, 우리는 가설 1의 분석을 위해서 정류장별 이용량 데이터를 이용하였다. 이를 위해서 다음과 같이 데이터를 불러오고, 정리하였다.

<pre>
<code>
area2code = {
    "서울": 11,
    "부산": 26,
    "대구": 27,
    "인천": 28,
    "광주": 29,
    "대전": 30,
    "울산": 31,
    "세종": 36,
    "경기": 41,
    "강원": 42,
    "충북": 43,
    "충남": 44,
    "전북": 45,
    "전남": 46,
    "경북": 47,
    "경남": 48,
    "제주": 50,
}
code2area = {
    11: "서울",
    26: "부산",
    27: "대구",
    28: "인천",
    29: "광주",
    30: "대전",
    31: "울산",
    36: "세종",
    41: "경기",
    42: "강원",
    43: "충북",
    44: "충남",
    45: "전북",
    46: "전남",
    47: "경북",
    48: "경남",
    50: "제주"
}
</code>
</pre>

<pre>
<code>
DM_STTNBY_USECNT_T_column_names = ["년도", "년월", "운행 일자", "요일 구분", "시간대", "이용자 유형 코드", "정산사 ID", "정산 지역 코드", "교통수단 구분 코드", \
                                   "정류장 ID", "시도 코드", "시군구 코드", "이용 지역 코드", "승차 인원", "하차 인원"]
dtype_dict = dict()
for name in DM_STTNBY_USECNT_T_column_names:
    if name == "이용자 유형 코드":
        dtype_dict[name]= 'str'
        continue
    if name == "교통수단 구분 코드":
        dtype_dict[name]= 'str'
        continue
    dtype_dict[name]= 'int64'

DM_STTNBY_USECNT_T = dask_cudf.read_csv("data/CARD/DM_STTNBY_USECNT_T.dat", sep="|", header=None, names=DM_STTNBY_USECNT_T_column_names, dtype=dtype_dict)
DM_STTNBY_USECNT_T["이용자 유형 코드"] = DM_STTNBY_USECNT_T["이용자 유형 코드"].replace("~", "99").astype("int8")

data_reduced = DM_STTNBY_USECNT_T.loc[DM_STTNBY_USECNT_T["시도 코드"]==area2code["서울"], :]
data_reduced = data_reduced[["운행 일자", "시간대", "이용자 유형 코드", "승차 인원", "하차 인원"]].groupby(["운행 일자", "시간대", "이용자 유형 코드"]).sum().compute()
data_reduced.reset_index(inplace=True)
</code>
</pre>

<pre>
<code>
DM_TFBY_USEV_SMY_column_names = ["운행 일자", "시도 코드", "시군구 코드", "교통수단 코드", "이용 건수"]
DM_TFBY_USEV_SMY = pd.read_csv("data/CARD/DM_TFBY_USEV_SMY.dat", sep="|", header=None, names=DM_TFBY_USEV_SMY_column_names)
date_list = sorted(DM_TFBY_USEV_SMY["운행 일자"].unique())[:151]
</code>
</pre>


***

## 분석 - 가설 1 검증

### 버스 및 지하철 이용량 분석 및 회복 양상 예측

먼저 우리는 시민들의 2019년과 2020년의 버스 및 지하철 이용량 차이를 분석하고, 이에 따라 2020년의 버스 및 지하철 이용량의 회복양상을 예측하고자 한다.

이를 위해서 가장 먼저 2019년, 2020년의 전체, 버스 그리고 지하철 이용 인원이 어떻게 다른지 분석하였다.


<pre>
<code>
plot2019 = np.where(tot_array_2019==0, np.nan, tot_array_2019.astype(np.float64))
plot2020 = np.where(tot_array_2020==0, np.nan, tot_array_2020.astype(np.float64))

idx_1_20 = offset_2020-1+20
x_max = len(plot2019.ravel())-1

fig = plt.figure(figsize=(10,8))
plt.plot(plot2019.ravel(), label="2019년")
plt.plot(plot2020.ravel(), label="2020년")
plt.vlines(idx_1_20, ymin=0, ymax = 1.3e7, color="red")
plt.grid()
plt.legend()
plt.xlim(xmin=0, xmax = x_max)
plt.ylim(ymin=0, ymax = 1.3e7)
plt.xticks(range(idx_1_20-20, 151, 20), range(-20,151-20, 20))
plt.xlabel("발생일 기준 날짜")
plt.ylabel("이용객수")
_ = plt.title("2019년/2020년 지하철 및 버스 일일 이용객 수의 비율")
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105437242-04366e00-5ca4-11eb-9880-e8fb44376920.png)

위 그래프와 같이 여러 스파이크가 나오게 되는데, 이는 주말과 주중의 이동 특성이 다르기 때문에 발생하는 것이다.

이에 더해 버스와 지하철 데이터에 대해서도 비교해보자.

다음 데이터는 해석의 편의를 위해 2020년/2019년으로 2020년 데이터에 2019년을 나누어 처리했다.
<pre>
<code>

</code>
</pre>

<pre>
<code>

</code>
</pre>

<pre>
<code>

</code>
</pre>

<pre>
<code>

</code>
</pre>

<pre>
<code>

</code>
</pre>