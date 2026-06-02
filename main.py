import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

train = pd.read_csv('train.csv')
# describe = train.describe(include='all')
# print(describe)


# Bertujuan untuk mencari missing values
missing_values = train.isnull().sum()

# Lalu kita kelompokan kolom kolom berdasarkan kuantitas missing valuesnya
less = missing_values[missing_values <= 1000].index
over = missing_values[missing_values > 1000].index

# Lalu kita cari dulu kolom yang berupa angka dengan missing values lebih kecil dari 1000
numeric_features = train[less].select_dtypes(include=['number']).columns
train[numeric_features] = train[numeric_features].fillna(train[numeric_features].median())

# setelah itu kita cari kolom yang berupa string dengan missing values lebih besar dari 1000
kategorical_features = train[less].select_dtypes(include=['str']).columns
for column in kategorical_features:
    train[column] = train[column].fillna(train[column].mode()[0])

df = train.drop(columns=over)
missing_values = df.isnull().sum()
# Output : Serius([] , dtype : int64)
print(missing_values[missing_values > 0])

# sekarang kita akan menangani outliers
# Cara Pertana mendefinisikan batas minimum dan batas maksimum
q1 = df[numeric_features].quantile(0.25)
q3 = df[numeric_features].quantile(0.75)
# print(q1, q3)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

df[numeric_features] = df[numeric_features].clip(
    lower=lower_bound,
    upper=upper_bound,
    axis=1
)

df = df.drop_duplicates()
# print(df.columns[df.columns.duplicated()])
# Label Encoder
label_encoder = LabelEncoder()
df_lencoder = pd.DataFrame(df)
for col in kategorical_features:
    df_lencoder[col] = label_encoder.fit_transform(df[col])

# print(df_lencoder.head())
# terapkan semua proses pembersihan data ke dalam dataframe
df = df_lencoder
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])