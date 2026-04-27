from api.deeplearning.finger_data_process import get_fingerprint,create_prediction_vector
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

df,unique_bssids =  get_fingerprint()

        # 分割数据集
X = df.drop(['x', 'y'], axis=1)
y = df[['x', 'y']]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


knn_param_grid = {'n_neighbors': range(1, 5), 'weights': ['uniform', 'distance']}
knn_grid_search = GridSearchCV(KNeighborsRegressor(), knn_param_grid, cv=5, scoring='neg_mean_squared_error')
# knn_grid_search.fit(X_train, y_train)

        # 训练随机森林模型
rf_param_grid = {'n_estimators': [5, 10, 20], 'max_features': ['auto', 'sqrt', 'log2']}
rf_grid_search = GridSearchCV(RandomForestRegressor(random_state=42), rf_param_grid, cv=5, scoring='neg_mean_squared_error')
# rf_grid_search.fit(X_train, y_train)