from django.urls import path
from . import views

urlpatterns = [

    # Dashboard

    path('', views.home, name='home'),

    # Shared X-ray image

    path('upload_xray/', views.upload_xray,
         name='upload_xray'),

    path('remove_xray/', views.remove_xray,
         name='remove_xray'),

    # Classification

    path('classification/', views.classification,
         name='classification'),

    path('classification_post/', views.classification_post,
         name='classification_post'),

    # Conformal Prediction

    path('conformal/', views.conformal,
         name='conformal'),

    path('conformal_post/', views.conformal_post,
         name='conformal_post'),

    # Medical Report Retrieval

    path('retrieve/', views.retrieve_reports,
         name='retrieve_reports'),

    path('retrieve_post/', views.retrieve_reports_post,
         name='retrieve_reports_post'),

    # Corruption Robustness

    path('robustness/', views.robustness,
         name='robustness'),

    path('robustness_post/', views.robustness_post,
         name='robustness_post'),

    # Research Performance

    path('performance/', views.performance,
         name='performance'),

]