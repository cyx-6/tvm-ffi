/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

int bias = 4;

int leaf(int x) { return x + 3; }
int add(int x) { return leaf(x) + 7; }
int scale(int x) { return x * 2; }

/* Volatile prevents the compiler from replacing dispatch with a direct call. */
int (*volatile table[])(int) = {add, scale};
int route(int x, int op) { return table[op & 1](x); }

int unused_library(int x) { return x * 99; }
int invoke_callback(int x, int (*callback)(int)) { return callback(x); }
