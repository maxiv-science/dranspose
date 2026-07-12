###################
# BUILD STEP
###################
FROM rust:1.77 as build

# create a new empty shell project
RUN USER=root cargo new --bin fast_ingester
WORKDIR /fast_ingester

# copy over your manifests
COPY ./perf/Cargo.lock ./Cargo.lock
COPY ./perf/Cargo.toml ./Cargo.toml

# this build step will cache your dependencies
RUN cargo build --release
RUN rm src/*.rs

# copy your source tree
COPY ./perf/src ./src

# build for release
RUN rm ./target/release/deps/fast_ingester*
RUN cargo build --release

###################
# RUN STEP
###################
FROM python:3

WORKDIR /tmp

COPY . /tmp

COPY --from=build /fast_ingester/target/release/fast_ingester /bin/

# Install dranspose when image is created
RUN python -m pip --no-cache-dir install ".[bench]"

# Pull worker code when image is run
RUN <<EOF cat >> /opt/start-dranspose.sh
#!/usr/bin/env bash
# Eg: scisw/detectors/slsdetectors/dev-maxiv-slsdetector
GIT_REPO=\$PAYLOAD_REPO
# Eg: main
GIT_REF=\$PAYLOAD_REF
GIT_URL="https://gitlab.maxiv.lu.se/\$GIT_REPO"
WORKER_CLASS="\$WORKER_CLASS"
REDUCER_CLASS="\$REDUCER_CLASS"
if [[ -n "\$WORKER_CLASS" ]]; then
  if [[ -n "\$REDUCER_CLASS" ]]; then
    echo "Set ONE of WORKER_CLASS or REDUCER_CLASS - not both"
    exit 1
    DRANSPOSE_COMMAND="dranspose worker -c \$WORKER_CLASS"
  fi
elif [[ -n "\$REDUCER_CLASS" ]]; then
  if [[ -n "\$WORKER_CLASS" ]]; then
    echo "Set ONE of WORKER_CLASS or REDUCER_CLASS - not both"
    exit 1
    DRANSPOSE_COMMAND="dranspose reducer -c \$REDUCER_CLASS"
  fi
else
    DRANSPOSE_COMMAND="dranspose"
fi

cd /tmp
git clone "\$GIT_URL" repo
cd repo
git checkout "\$GIT_REF"
git log -n 3

echo "Done, starting dranspose"
\$DRANSPOSE_COMMAND
EOF

RUN chmod a+x /opt/start-dranspose.sh

CMD ["/opt/start-dranspose.sh"]
