import { NextResponse } from "next/server";
import { createSystem, listSystems } from "@/lib/storage";

export async function GET() {
  const systems = await listSystems();
  return NextResponse.json(systems);
}

export async function POST() {
  const system = await createSystem();
  return NextResponse.json(system, { status: 201 });
}
