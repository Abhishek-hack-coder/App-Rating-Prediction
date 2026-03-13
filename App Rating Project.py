#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[2]:


#reading the data file using pandas
df=pd.read_csv('googleplaystore.csv')


# In[3]:


df.head()


# In[4]:


#Looking for null values in the dataframe
df.isna().sum()


# In[5]:


#Dropping the value with null data
df=df.dropna()
df.shape


# In[6]:


#Fixing the formatting of data if any irregularities are found
df.info()


# In[7]:


#Changing the datatypes of column having inconsistent type
#1. Changing reviews column to int
df['Reviews']=df['Reviews'].astype(int)
#2. Converting size column o uniform format and unit
df['Unit']=df['Size'].str[-1]
df['Unit'].unique()


# In[8]:


df=df.drop("Unit",axis=1)


# In[9]:


df.head()


# In[10]:


#Creating a function to convert size column into uniform unit
def unit_conversion(x):
    if 'k' in x:
        return float(x.replace('k',''))
    if 'M' in x:
        return float(x.replace('M',''))*1000
    if 'e' in x:
        return 0.0
    
    
df['Size']=df['Size'].apply(unit_conversion)


# In[11]:


df.tail(10)


# In[12]:


# Removing + sign from installs and Changing the lastt Updated colum to datetime value
df['Installs']=df['Installs'].str.replace('+','')
df['Installs']=df['Installs'].str.replace(',','')
df['Installs']=df['Installs'].astype(int)
df['Last Updated']=pd.to_datetime(df['Last Updated'])
df.head(10)


# In[13]:


#Seeing if we have any value other than 0 for price column and then convert it to float type
df['Price'].unique()


# In[14]:


df['Price']=df['Price'].str.replace('$','', regex=False)


# In[15]:


df['Price']=df['Price'].astype(float)


# In[16]:


df.head()


# In[17]:


#Final result after all the conversions
df.info()


# In[18]:


#Sanity Check
#1.Average rating should be between 1 and 5 as only these values are allowed on the play store. Drop the rows that have a value 
#outside this range.
outlier=df[(df['Rating']>5.0)&(df['Rating']<1.0)].index
df.drop(outlier, inplace=True)
df.shape


# The same size of data implies that there were no value beyond the given range.

# In[19]:


#2. Reviews should not be more than installs as only those who installed can review the app. If there are any such records, 
#drop them.
outlier=df[(df['Reviews']>df['Installs'])].index
df.drop(outlier, inplace=True)
df.shape


# The change in size of data denotes there were few values that were not compliant and were dropped form the dataframe.

# In[20]:


#3. For free apps (type = “Free”), the price should not be >0. Drop any such rows.
outlier = df[(df['Type'] == "Free") & (df['Price'] > 0.0)].index
df.drop(outlier, inplace=True)
df.shape


# The same size of data implies that there were no value beyond the given criteria.

# In[21]:


#Univariate Analysis
#1. Boxplot for price to  get the outliers
plt.figure(figsize=(8,5))
sns.boxplot(x='Price',data=df)
plt.title('Prices')
plt.show()


# The above graph shows there are few apps that have higher price aas compared to the others applications of similar category onn the play store.

# In[22]:


#2. Boxplot for reviews to get the outliers
plt.figure(figsize=(8,5))
sns.boxplot(x='Reviews', data=df)
plt.title('Reviews')
plt.show()


# There are definetly few applications having high number of reviews 

# In[23]:


plt.figure(figsize=(8,5))
plt.hist(df['Rating'])


# The above graph describes the left skewness i.e. most applications have high ratings, mostly near 4.5

# In[24]:


plt.figure(figsize=(8,5))
plt.hist(df['Size'])


# The above graph describes the right skewness,, i.e. the most apps have are not very large in size.

# In[25]:


#Outlier treatment
#1. Checking for applications having price near $200 if the price  is 200 or higher then drop the rows from the dataset
df.shape
outlier=df[df['Price']>200].index
df.drop(outlier, inplace=True)
df.shape


# In[26]:


#2. Checking for application having more than 2 million reviews and drop them
outlier=df[df['Reviews']>20000000].index
df.drop(outlier, inplace=True)
df.shape


# In[27]:


#3. Checking for application with very high number of installs and  dropping them based on thhe percentile
percentile=[10, 25, 50, 70, 90, 95, 99]
df.quantile([0.1,0.25,0.5,0.7,0.9,0.95,0.99],axis=0)


# In[28]:


#Deciding the threshhold and then drpping the values that go beyond the threshhold
#Since the data is highly skewed then we can consider droppin the applications having installs  greater than 10000000
outlier=df[df['Installs']>10000000].index
df.drop(outlier,inplace=True)
df.shape


# In[29]:


#Bivariate Analysis
#1. Plot for rating vs Price
sns.scatterplot(x='Rating',y='Price', data=df)


# In[31]:


sns.jointplot(df.Rating, df.Price)


# Observation from above plot:
# 
# *  Positive relationship: As ratings increase, prices generally tend to increase, suggesting higher-rated items are often priced higher.
# 
# * High density around 4–4.5 ratings: Most data points cluster between ratings of ~3.5 to 4.5, indicating many products fall in this range.
# 
# * Prices mostly low: The majority of items are priced below ~15, even among higher-rated products.
# 
# * Outliers present: There are a few high-price outliers (e.g., prices around 40–80) mostly at higher ratings, but they are rare.
# 
# * Greater price spread at high ratings: At lower ratings, prices are tightly clustered near zero, while price variability increases as ratings rise.
# 
# Overall, the plot suggests that higher ratings are associated with higher and more variable prices, but most products remain relatively inexpensive.

# In[35]:


sns.jointplot(x='Rating', y='Size', data=df)


# Observations from above plot:
# * Positive association: As ratings increase, the size of items generally tends to be larger.
# 
# * Strong clustering at high ratings: Most data points are concentrated between ratings of ~3.5 to 5.0, indicating many highly rated items.
# 
# * Wide size variation: For higher ratings, sizes vary greatly (from very small to very large), showing that size does not strictly determine rating.
# 
# * Lower ratings, smaller sizes: Items with low ratings (1–2.5) are mostly smaller in size, with fewer large-size outliers.
# 
# * Outliers present: A few items with very large sizes (near 100,000) appear across mid-to-high ratings.
# 
# Overall, higher-rated items tend to be larger, but size alone does not guarantee a high rating, as there is significant variability.

# In[36]:


sns.boxplot(x='Rating', y='Content Rating', data=df)


# Conclusion from above graph:
# 
# * Mature 17+ and Adults only 18+ content tends to be liked slightly more. They have higher median ratings and less variation, meaning users rate them more consistently.
# 
# * Everyone and Teen content has more spread in ratings and more low-rating outliers, suggesting mixed user experiences.
# 
# * Everyone 10+ sits in the middle, with moderate ratings and variability.
# 
# * Unrated content doesn’t show a clear pattern due to very few data points.
# 
# Final Conclusion:
# 
# Some types are liked better—adult-targeted content generally receives slightly higher and more consistent ratings, while content aimed at broader audiences shows more variability. However, the overall difference is modest, as most categories still cluster around ratings of 4–4.5.

# In[40]:


plt.figure(figsize=(6,18))
sns.boxplot(x='Rating',  y='Category', data=df)


# Conclusion from above graph:
# 
# * High Median Ratings: Most categories show a median (the line inside the box) rating between 4.0 and 4.5.
#     
# * Categories with the Highest Ratings: The EVENTS category appears to have one of the highest median ratings and a relatively compact distribution, suggesting consistent high satisfaction.

# In[41]:


#Data Preprocessing
inp1 = df.copy()


# In[42]:


inp1.Installs.describe()


# In[43]:


inp1.Installs = inp1.Installs.apply(np.log1p)


# In[44]:


inp1.Reviews.describe()


# In[45]:


inp1.Reviews = inp1.Reviews.apply(np.log1p)


# In[46]:


inp1.dtypes


# In[49]:


inp1.drop(['App','Last Updated','Current Ver','Android Ver'], axis=1, inplace=True)


# In[50]:


inp1.shape


# In[51]:


df.shape


# In[52]:


inp2=pd.get_dummies(inp1,drop_first=True)


# In[53]:


inp2.columns


# In[54]:


from sklearn.model_selection import train_test_split


# In[55]:


df_train, df_test = train_test_split(inp2, train_size=0.7, random_state=100)


# In[57]:


df_train.shape, df_test.shape


# In[58]:


X_train=df_train.pop('Rating')


# In[59]:


y_train=df_train


# In[60]:


X_test=df_test.pop('Rating')


# In[61]:


y_test=df_test


# In[64]:


from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(y_train,X_train)


# In[65]:


#Finding the R2 Score from the data
from sklearn.metrics import r2_score


# In[66]:


X_train_predict = lr.predict(y_train)
r2_score(X_train, X_train_predict)


# In[67]:


#Making preddiction on test set
X_test_predict = lr.predict(y_test)
r2_score(X_test,X_test_predict)


# In[ ]:




