# Coral Dev Board Micro flashing environment
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive

# Install all required dependencies in one shot
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    make \
    usbutils \
    libusb-1.0-0 \
    libusb-1.0-0-dev \
    libhidapi-hidraw0 \
    libhidapi-libusb0 \
    libhidapi-dev \
    libudev-dev \
    nano \
    && apt-get clean

# Install cmake 3.18
RUN pip3 install cmake==3.18.0

# Fix cmake path
RUN ln -sf /usr/local/lib/python3.8/dist-packages/cmake/data/bin/cmake /usr/local/bin/cmake

# Install Python dependencies
RUN pip3 install hexformat hidapi progress pyserial pyusb

# Set working directory
WORKDIR /coralmicro

CMD ["/bin/bash"]
