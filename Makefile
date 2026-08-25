CXX = g++
CXXFLAGS = -O2 -std=c++17 -Wall
NVCC = nvcc
NVCCFLAGS = -O2 --std=c++17
LDFLAGS = -lm

HAS_CUDA := $(shell nvcc --version 2>/dev/null | grep -q "release" && echo 1 || echo 0)

ifeq ($(HAS_CUDA),1)
    SRCS = main.cpp detector.cpp basefinder.cpp gpukernels.cu
    CXXFLAGS += -DCUDA_AVAILABLE
else
    SRCS = main.cpp detector.cpp basefinder.cpp
    CXXFLAGS += -DCPU_ONLY
endif

OBJS = $(SRCS:.cpp=.o)
OBJS := $(OBJS:.cu=.o)

TARGET = mcbase

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJS) $(TARGET)

.PHONY: all clean
