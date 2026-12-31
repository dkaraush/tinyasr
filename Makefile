PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
PKGCONFIGDIR ?= $(LIBDIR)/pkgconfig
DESTDIR ?=

CARGO ?= cargo
CC ?= cc
INSTALL ?= install
PKG_CONFIG ?= pkg-config
TARGET ?=
CARGO_FLAGS ?=
CFLAGS ?=
LDFLAGS ?=

VERSION ?= $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1)
SOVERSION ?= $(firstword $(subst ., ,$(VERSION)))
MINOR_VERSION ?= $(word 2,$(subst ., ,$(VERSION)))

CARGO_TARGET_DIR ?= $(CURDIR)/target
TARGET_FLAG := $(if $(TARGET),--target "$(TARGET)")
TARGET_SUBDIR := $(if $(TARGET),$(TARGET)/,)
STATIC_DIR := $(abspath $(CARGO_TARGET_DIR)/$(TARGET_SUBDIR)release)
CDYLIB_DIR := $(abspath $(CARGO_TARGET_DIR)/$(TARGET_SUBDIR)release-cdylib)
PC_FILE := $(CDYLIB_DIR)/tinyasr.pc
CTEST_DIR := $(CDYLIB_DIR)/c-test

# Preserve relocatable ${exec_prefix}/${prefix} variables when LIBDIR/INCLUDEDIR
# stay under PREFIX (enables `pkg-config --define-prefix`).
ifeq ($(LIBDIR),$(PREFIX)/lib)
  LIBDIR_PC := $${exec_prefix}/lib
else
  LIBDIR_PC := $(LIBDIR)
endif
ifeq ($(INCLUDEDIR),$(PREFIX)/include)
  INCLUDEDIR_PC := $${prefix}/include
else
  INCLUDEDIR_PC := $(INCLUDEDIR)
endif

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LIB_SRC := $(CDYLIB_DIR)/libtinyasr.dylib
  LIB_VER := libtinyasr.$(VERSION).dylib
  LIB_SO := libtinyasr.$(SOVERSION).dylib
  LIB_LINK := libtinyasr.dylib
  LIBS_PRIVATE := -liconv -lSystem -lm
  CDYLIB_LINK_ARG := -C link-arg=-Wl,-install_name,@rpath/$(LIB_SO)
else ifeq ($(UNAME_S),OpenBSD)
  LIB_SRC := $(CDYLIB_DIR)/libtinyasr.so
  LIB_VER := libtinyasr.so.$(SOVERSION).$(MINOR_VERSION)
  LIB_SO := libtinyasr.so.$(SOVERSION).$(MINOR_VERSION)
  LIB_LINK := libtinyasr.so
  LIBS_PRIVATE := -lpthread -lm
  CDYLIB_LINK_ARG := -C link-arg=-Wl,-soname,$(LIB_SO)
else ifneq (,$(filter FreeBSD NetBSD DragonFly,$(UNAME_S)))
  LIB_SRC := $(CDYLIB_DIR)/libtinyasr.so
  LIB_VER := libtinyasr.so.$(VERSION)
  LIB_SO := libtinyasr.so.$(SOVERSION)
  LIB_LINK := libtinyasr.so
  LIBS_PRIVATE := -lpthread -lm
  CDYLIB_LINK_ARG := -C link-arg=-Wl,-soname,$(LIB_SO)
else
  LIB_SRC := $(CDYLIB_DIR)/libtinyasr.so
  LIB_VER := libtinyasr.so.$(VERSION)
  LIB_SO := libtinyasr.so.$(SOVERSION)
  LIB_LINK := libtinyasr.so
  LIBS_PRIVATE := -lgcc_s -lpthread -lm -ldl
  CDYLIB_LINK_ARG := -C link-arg=-Wl,-soname,$(LIB_SO)
endif

RPATH_FLAG := -Wl,-rpath,"$(CTEST_DIR)"

.PHONY: all build build-static build-cdylib pc install uninstall test-pc test-c clean

all: build pc

build: build-static build-cdylib

build-static:
	$(CARGO) build --release --features c-api $(TARGET_FLAG) $(CARGO_FLAGS)

build-cdylib:
	$(CARGO) rustc --profile release-cdylib --features c-api --crate-type=cdylib $(TARGET_FLAG) $(CARGO_FLAGS) -- $(CDYLIB_LINK_ARG)

pc:
	@mkdir -p "$(CDYLIB_DIR)"
	PREFIX_VAL='$(PREFIX)' \
	LIBDIR_VAL='$(LIBDIR_PC)' \
	INCLUDEDIR_VAL='$(INCLUDEDIR_PC)' \
	VERSION_VAL='$(VERSION)' \
	LIBS_PRIV_VAL='$(LIBS_PRIVATE)' \
	awk '{ \
	  line = $$0; \
	  repl["@PREFIX@"] = ENVIRON["PREFIX_VAL"]; \
	  repl["@LIBDIR_PC@"] = ENVIRON["LIBDIR_VAL"]; \
	  repl["@INCLUDEDIR_PC@"] = ENVIRON["INCLUDEDIR_VAL"]; \
	  repl["@VERSION@"] = ENVIRON["VERSION_VAL"]; \
	  repl["@LIBS_PRIVATE@"] = ENVIRON["LIBS_PRIV_VAL"]; \
	  for (k in repl) { \
	    while ((pos = index(line, k)) > 0) { \
	      line = substr(line, 1, pos - 1) repl[k] substr(line, pos + length(k)); \
	    } \
	  } \
	  print line; \
	}' tinyasr.pc.in > "$(PC_FILE)"

install: all
	$(INSTALL) -d "$(DESTDIR)$(LIBDIR)" "$(DESTDIR)$(INCLUDEDIR)" "$(DESTDIR)$(PKGCONFIGDIR)"
	$(INSTALL) -m 0755 "$(LIB_SRC)" "$(DESTDIR)$(LIBDIR)/$(LIB_VER)"
ifeq ($(UNAME_S),Darwin)
	install_name_tool -id "$(LIBDIR)/$(LIB_SO)" "$(DESTDIR)$(LIBDIR)/$(LIB_VER)"
endif
	ln -sf "$(LIB_VER)" "$(DESTDIR)$(LIBDIR)/$(LIB_SO)"
	ln -sf "$(LIB_SO)" "$(DESTDIR)$(LIBDIR)/$(LIB_LINK)"
	$(INSTALL) -m 0644 "$(STATIC_DIR)/libtinyasr.a" "$(DESTDIR)$(LIBDIR)/libtinyasr.a"
	$(INSTALL) -m 0644 include/tinyasr.h "$(DESTDIR)$(INCLUDEDIR)/tinyasr.h"
	$(INSTALL) -m 0644 include/tinylid.h "$(DESTDIR)$(INCLUDEDIR)/tinylid.h"
	$(INSTALL) -m 0644 "$(PC_FILE)" "$(DESTDIR)$(PKGCONFIGDIR)/tinyasr.pc"

uninstall:
	rm -f "$(DESTDIR)$(LIBDIR)/$(LIB_VER)" \
	      "$(DESTDIR)$(LIBDIR)/$(LIB_SO)" \
	      "$(DESTDIR)$(LIBDIR)/$(LIB_LINK)" \
	      "$(DESTDIR)$(LIBDIR)/libtinyasr.a" \
	      "$(DESTDIR)$(INCLUDEDIR)/tinyasr.h" \
	      "$(DESTDIR)$(INCLUDEDIR)/tinylid.h" \
	      "$(DESTDIR)$(PKGCONFIGDIR)/tinyasr.pc"

test-pc: pc
	PKG_CONFIG_PATH="$(CDYLIB_DIR)" $(PKG_CONFIG) --validate tinyasr

test-c: build-cdylib
	@rm -rf "$(CTEST_DIR)"
	@mkdir -p "$(CTEST_DIR)"
	cp "$(LIB_SRC)" "$(CTEST_DIR)/$(LIB_VER)"
	ln -sf "$(LIB_VER)" "$(CTEST_DIR)/$(LIB_SO)"
	ln -sf "$(LIB_SO)" "$(CTEST_DIR)/$(LIB_LINK)"
	$(CC) -std=c11 -Wall -Wextra -Werror -Wpedantic $(CFLAGS) -Iinclude tests/test_c_ffi.c \
	    -L"$(CTEST_DIR)" -ltinyasr $(RPATH_FLAG) $(LDFLAGS) -o "$(CTEST_DIR)/test_c_ffi"
	"$(CTEST_DIR)/test_c_ffi"

clean:
	rm -rf "$(CTEST_DIR)" "$(PC_FILE)"
