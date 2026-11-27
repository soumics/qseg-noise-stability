FROM python:3.9
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.11.4 scikit-image==0.22.0 scikit-learn==1.3.2 pillow matplotlib
WORKDIR /work
