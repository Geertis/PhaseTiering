CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra
BUILD   := build

.PHONY: all clean check

all: $(BUILD)/libhost_pm.so $(BUILD)/pt_v34_guest_agent $(BUILD)/pt_v32_guest_agent $(BUILD)/v33_burst

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libhost_pm.so: src/host/libhost_pm.c | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $<

$(BUILD)/pt_v34_guest_agent: src/guest/pt_v34_guest_agent.c | $(BUILD)
	$(CC) $(CFLAGS) -static -pthread -o $@ $<

$(BUILD)/pt_v32_guest_agent: src/guest/pt_v32_guest_agent.c | $(BUILD)
	$(CC) $(CFLAGS) -static -o $@ $<

$(BUILD)/v33_burst: src/guest/v33_burst.c | $(BUILD)
	$(CC) $(CFLAGS) -static -o $@ $<

check: all
	python3 -m py_compile src/host/*.py src/guest/*.py experiments/*/*.py

clean:
	rm -rf $(BUILD)
