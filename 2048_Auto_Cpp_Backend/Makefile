CXX = g++
CXXFLAGS = -O3 -Wall -Wextra -std=c++17 -fPIC -shared
# Optional: -march=native for local max performance
# CXXFLAGS += -march=native

TARGET = 2048_engine.so

SRCS = engine.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRCS)

clean:
	rm -f $(TARGET)
