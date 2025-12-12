#pragma once

#ifndef PARSE_CONFIG_H
#define PARSE_CONFIG_H

struct WorkloadConfig;

void print_help();

WorkloadConfig parse_config(int argc, char **argv);

#endif //PARSE_CONFIG_H
