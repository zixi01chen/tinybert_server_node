# tinybert_server_node

The project shows the usage of quanti tinybert model in http server mode on Sunrise X5 board.

## Preperation

- Download the Repository

```shell
git clone https://github.com/zixi01chen/tinybert_server_node
```

- Download third party

```shell
cd tinybert_server_node

wget https://raw.githubusercontent.com/yhirose/cpp-httplib/master/httplib.h

wget https://raw.githubusercontent.com/nlohmann/json/develop/single_include/nlohmann/json.hpp
```

- Build on Sunrise X5 borad.

```shell
cd tinybert_server_node

bash build.sh
```

## Runtime

### Server

```shell
./build_arm/user_app
```

### Client

```shell
curl -X POST http://10.112.148.128:10000/infer -H "Content-Type: application/json" -d '{"text":"向前出发"}'
```

Get Result:

```{"confidence":0.8853142261505127,"id":6,"label":"前进"}```
